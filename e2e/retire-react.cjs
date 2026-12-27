'use strict'
// Same Obrain directory, TCP port, URL, Chromium profile and login. First
// load the pinned React client, then restart without its files or CLI flags.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { join, basename } = require('node:path')
const { execFile } = require('node:child_process')
const restart = require('node:util').promisify(execFile)
const {env} = process
const baseURL = env.PO_TEST_URL
const list = '/workspace/convergence/notes'
const bookmark = list + '?from=before%20migration'
const content = ['Written before UI replacement', 'Written after UI replacement']
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_RETIRE_REACT, '1')
assert.equal(env.PO_LEPTOS_ONLY, '0')
assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
assert(basename(env.TMPDIR).startsWith('po-ws-'))

async function run(browser) {
  const context = await browser.newContext({baseURL, locale:'en-US'})
  const auth = await context.request.post('/auth/login', {
    data:{email:env.PO_TEST_EMAIL, password:env.PO_TEST_PASSWORD}, maxRedirects:0
  })
  assert(auth.ok())
  const headers = {Authorization: 'Bearer ' + (await auth.json()).token}
  async function api(method, path, data) {
    const response = await context.request.fetch(path, {method, data, headers, maxRedirects:0})
    assert(response.ok(), method+' '+path+' returned '+response.status())
    if (method !== 'PATCH') return response.json()
  }
  const notes = '/api/notes'
  const snapshot = notes + '?workspace_slug=convergence&snapshot=true&offset=0&limit=100'
  assert.equal((await api('GET',snapshot)).total,0)
  // An ordinary human note may be promoted on startup. That is a real
  // history change and must invalidate its snapshot. Start consolidated so
  // only our explicit edit changes this witness during the UI replacement.
  const {id} = await api('POST',notes,{project_id:env.PO_TEST_PROJECT, note_type:'tip',
    importance:'critical', content:content[0]})
  assert.match(id,/^[a-f0-9-]{36}$/)
  async function observe(text) {
    const ref = await api('GET',snapshot)
    assert.match(ref.revision, /^[0-9a-f]{64}$/)
    assert.equal(ref.total,1)
    assert.deepEqual(ref.items.map(n => [n.id,n.project_id,n.content,n.importance,n.memory_horizon]),
      [[id,env.PO_TEST_PROJECT,text,'critical','consolidated']])
    return ref
  }
  let baseline = await observe(content[0])
  const evidence = [], legacy = new Set(), errors = []
  for (const [phase, text] of [content[0], ...content].entries()) {
    if (phase) await restart(env.PO_TEST_RESTART,[],{timeout:190000})
    const mode = await api('GET','/next/po-mode.json')
    assert.equal(mode.leptos_only,phase>0)
    const page = await context.newPage()
    const resources = new Set(), authFlow = []
    page.on('pageerror', e => errors.push(e.message))
    page.on('request', r => {
      const path = new URL(r.url()).pathname
      if (path.startsWith('/assets/') || r.resourceType()==='script') resources.add(path)
      if (path==='/auth/login') errors.push('requested a second login')
    })
    page.on('response', r => {
      const path = new URL(r.url()).pathname
      if (path==='/auth/me'||path==='/auth/refresh') authFlow.push([path,r.status()])
    })
    await page.goto(bookmark)
    const selector = phase ? '.po-rows > li .po-row-link' : 'ul li a'
    const row = page.locator(selector + '[href*="/notes/' + id + '"]')
    await row.waitFor()
    assert.equal((await row.innerText()).trim(), text)
    const here = new URL(page.url())
    assert.equal(here.pathname, (phase ? '/next' : '')+list)
    const ref = await observe(text)
    assert.deepEqual(ref.items,baseline.items)
    assert.equal(ref.revision,baseline.revision)
    if (!phase) {
      for (const path of resources) if (path.startsWith('/assets/') && path.endsWith('.js')) legacy.add(path)
      assert(legacy.size>0,'React witness was not loaded')
    } else {
      const redirect = await context.request.get(bookmark,{maxRedirects:0})
      assert.equal(redirect.status(),307)
      assert.equal(redirect.headers().location,'/next'+bookmark)
      assert.deepEqual(authFlow,[['/auth/refresh',200],['/auth/me',200]])
      assert(![...resources].some(p=>p.startsWith('/assets/')), 'loaded a retired resource')
      assert([...resources].some(p=>p.startsWith('/next/') && p.endsWith('.js')))
      for (const path of legacy) {
        assert.equal((await context.request.get(path, {maxRedirects:0})).status(),404)
      }
    }
    await page.close()
    assert.deepEqual(errors,[])
    evidence.push({client:phase?'leptos':'react',revision:ref.revision,rows:ref.total})
    if (phase===1) {
      await api('PATCH',notes+'/'+id,{content:content[1]})
      baseline = await observe(content[1])
      assert.notEqual(baseline.revision,ref.revision)
    }
  }
  assert.equal(evidence[0].revision,evidence[1].revision)
  assert.notEqual(evidence[1].revision,evidence[2].revision)
  await context.close()
  console.log(JSON.stringify({retiredScripts:legacy.size,restarts:2,evidence}))
}

chromium.launch({headless:true,executablePath:env.PO_CHROMIUM}).then(async browser => {
  try { await run(browser) } finally { await browser.close() }
}).catch(e => { console.error(e);process.exitCode=1 })
