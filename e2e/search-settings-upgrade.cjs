'use strict'
// launch.py only. Register a declaration under .invalid, never run a search.
// In the same profile the neural router deliberately forgets runtime changes.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { basename, join } = require('node:path')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const {env} = process
const baseURL = env.PO_TEST_URL
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
assert(basename(env.TMPDIR).startsWith('po-ws-'))
const root = '/next/workspace/convergence/'
const engines = '/api/chat/search-engines'
const config = '/api/neural-routing/config'
const status = '/api/neural-routing/status'
const declaration = {id:'local-proof',engine:'searxng',base_url:'https://example.invalid/search'}
const errors = [], sent = [], writes = [], checks = []
const button = (root, name) => root.getByRole('button', {name, exact:true})

async function session(browser) {
  const context = await browser.newContext({baseURL, locale:'en-US'})
  const login = await context.request.post('/auth/login', {
    data:{email:env.PO_TEST_EMAIL,password:env.PO_TEST_PASSWORD}, maxRedirects:0
  })
  assert(login.ok())
  const headers = {Authorization:'Bearer ' + (await login.json()).token}
  const api = async (path, method = 'GET', data) => {
    const response = await context.request.fetch(path, {headers, method, data, maxRedirects:0})
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    if (response.status() !== 204) return response.json()
  }
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  await page.route(/^https?:/, route => {
    const r = route.request()
    const {origin, pathname} = new URL(r.url())
    if (origin !== baseURL) {
      errors.push('off-origin HTTP request')
      return route.abort()
    }
    if (pathname.startsWith('/api/') && r.method() !== 'GET') sent.push([r.method(),pathname])
    return route.continue()
  })
  const form = page.locator('dialog[open]')
  const field = name => form.getByLabel(name, {exact:true})
  const save = button(form, 'Save')
  const reject = async message => {
    await save.click()
    await form.getByRole('alert').filter({hasText:message}).waitFor()
    assert.equal(sent.length, writes.length)
  }
  const submit = async (method, path, body, expected) => {
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url() === baseURL + path && r.request().method() === method),
      save.click()
    ])
    assert.equal(response.status(), expected)
    assert.deepEqual(response.request().postDataJSON(),body)
    writes.push({method,path,status:expected})
    if (response.ok()) await form.waitFor({state:'hidden'})
    else await form.getByRole('alert').waitFor()
    return response.json()
  }
  return {context, api, page, form, field, reject, submit}
}

async function register({page,api,field,reject,submit}, before) {
  await page.goto(root + 'admin')
  await button(page, 'Add search engine').click()
  assert.equal(await field('Engine').inputValue(), 'searxng')
  await field('Engine ID').fill('bad:id')
  await field('Base URL').fill(declaration.base_url)
  await reject('Use up to 48')
  await field('Engine ID').fill(declaration.id)
  await field('Base URL').fill('https://example.invalid/?extra=value')
  await reject('Enter an HTTP or HTTPS URL')
  await field('Base URL').fill(declaration.base_url)
  const saved = await submit('POST', engines, declaration, 201)
  assert.deepEqual(saved, {...declaration, credential_ref:'none', origin:'https://example.invalid',
    grant_id:'tool:' + declaration.id, key_granted:true})
  await page.getByText(declaration.id, {exact:true}).waitFor()
  const listed = await api(engines)
  assert.deepEqual(listed.filter(e => e.id === saved.id), [saved])
  assert.deepEqual(listed.filter(e => e.id !== saved.id), before)
  const scoped = await api(engines + '?project=ws-proof')
  assert.deepEqual(scoped.find(e => e.id === saved.id), {...saved, origin_consented:false})
  checks.push('declared without project consent')
  return listed
}

async function openRouter({page,field}, before) {
  await page.goto(root + 'neural-routing')
  await button(page, 'Configure neural routing').click()
  assert.equal(await field('Routing mode').inputValue(), before.mode)
  assert.equal(await field('Number of neighbors').inputValue(), String(before.nn.top_k))
  assert.equal(await field('Inference timeout (ms)').inputValue(), String(before.inference.timeout_ms))
  assert.equal(await field('Collection').isChecked(), before.collection.enabled)
}

async function configure(client, before) {
  const {api, page, field, reject, submit} = client
  await openRouter(client, before)
  const mode = before.mode === 'nn' ? 'full' : 'nn'
  const top = before.nn.top_k === 3 ? 4 : 3
  const score = before.nn.min_similarity === 0.5 ? 0.25 : 0.5
  await field('Routing mode').selectOption(mode)
  await field('Number of neighbors').fill('0')
  await reject('Use positive integers')
  await field('Number of neighbors').fill(String(top))
  await field('Minimum similarity (0 to 1)').fill('1.5')
  await reject('Use positive integers')
  await field('Minimum similarity (0 to 1)').fill(String(score))
  const changed = await submit('PUT',config,{mode,nn_top_k:top,nn_min_similarity:score},200)
  assert.equal(changed.ok,true)
  const next = {...before,mode,nn:{...before.nn,top_k:top,min_similarity:score}}
  assert.deepEqual((await api(config)).config, next)
  assert.equal((await api(status)).mode, mode)
  await page.locator('.po-row-title').filter({hasText:mode+' ·'}).waitFor()
  checks.push('partial runtime edit and status')
}

async function run(browser) {
  let original, before, listed
  for (const phase of ['write','reopen','verify']) {
    if (phase !== 'write') await restart(env.PO_TEST_RESTART,[],{timeout:190000})
    const client = await session(browser)
    const {context,page,api,field,reject,submit} = client
    if (phase === 'write') {
      original = await api(engines)
      before = (await api(config)).config
      listed = await register(client, original)
      await configure(client, before)
    } else {
      assert.deepEqual((await api(config)).config, before)
      assert.deepEqual(await api(engines), phase === 'reopen' ? listed : original)
      checks.push(phase + ' checked both lifetimes')
      if (phase === 'reopen') {
        await page.goto(root + 'admin')
        await page.getByText(declaration.id,{exact:true}).waitFor()
        await button(page, 'Add search engine').click()
        const duplicate = {...declaration,base_url:'https://other.invalid/search'}
        await field('Engine ID').fill(duplicate.id)
        await field('Base URL').fill(duplicate.base_url)
        await submit('POST',engines,duplicate,409)
        assert.deepEqual(await api(engines), listed)
        // Remove only the test entry through the fixture API.
        await api(engines + '/' + declaration.id,'DELETE')
        await openRouter(client,before)
        const timeout = before.inference.timeout_ms === 40 ? 45 : 40
        await api(config,'PUT',{inference_timeout_ms:timeout})
        const concurrent = await api(config)
        assert.equal(concurrent.config.inference.timeout_ms,timeout)
        await field('Number of neighbors').fill(String(before.nn.top_k + 1))
        await reject('Routing changed elsewhere')
        assert.deepEqual(await api(config), concurrent)
        checks.push('duplicate and stale edits rejected')
      }
    }
    await context.close()
    assert.deepEqual(errors,[])
  }
  assert.deepEqual(sent,writes.map(w => [w.method,w.path]))
  assert.equal(writes.length,3)
  console.log(JSON.stringify({client:'leptos',writes,checks,restarts:2}))
}

chromium.launch({headless:true,executablePath:env.PO_CHROMIUM}).then(async browser => {
  try { await run(browser) } finally { await browser.close() }
}).catch(e => { console.error(e);process.exitCode=1 })
