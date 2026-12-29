// Test the actual distribution, including an old bookmark, signing in,
// editing in the browser, and a second process without the CLI override.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { promisify } = require('node:util')
const exec = promisify(require('node:child_process').execFile)
const baseURL = process.env.PO_TEST_URL
assert.equal(process.env.PO_ISOLATED_OBRAIN, '1')
assert.equal(process.env.PO_LEPTOS_ONLY, '1')
assert.equal(new URL(baseURL).hostname, '127.0.0.1')
const visible = { timeout: 30000 }
const evidence = []

async function qualify(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const page = await context.newPage()
  const errors = [], scripts = new Set()
  page.on('pageerror', e => errors.push(e.message))
  context.on('request', request => {
    const { pathname } = new URL(request.url())
    if (request.resourceType() === 'script' || pathname.includes('/assets/')) scripts.add(pathname)
  })
  const api = context.request
  async function checkPackage() {
    const mode = await api.get('/next/po-mode.json')
    assert.match(mode.headers()['cache-control'] || '', /no-store/)
    assert.equal((await mode.json()).leptos_only, true)
    for (const [from,to] of [
      ['/', '/next/'], ['/login', '/next/'], ['/workspace-selector', '/next/'],
      ['/workspace/convergence', '/next/workspace/convergence/today'],
      ['/workspace/convergence/notes?q=avant%20apres', '/next/workspace/convergence/notes?q=avant%20apres'],
      ['/plans', '/next/?open=plans'],
    ]) {
      const r = await api.get(from, { maxRedirects: 0 })
      assert.equal(r.status(), 307, from)
      assert.equal(r.headers().location, to, from)
    }
    assert.equal((await api.get('/assets/old-index.js')).status(), 404)
    assert.equal((await api.post('/workspace/convergence/notes')).status(), 404)
  }
  await checkPackage()
  await page.goto('/workspace-selector')
  await page.locator('input[type=email]').fill(process.env.PO_TEST_EMAIL)
  await page.locator('input[type=password]').fill(process.env.PO_TEST_PASSWORD)
  const login = page.waitForResponse(r => r.url().endsWith('/auth/login'))
  await page.locator('button[type=submit]').click()
  const auth = await login
  assert(auth.ok(), 'password login failed')
  const headers = { Authorization: 'Bearer '+(await auth.json()).token }
  const route = '/next/workspace/reprise/today'
  await page.locator('a[href="/next/workspace/convergence/today"]').waitFor(visible)
  await page.locator('.po-page-head button').click()
  const form = page.locator('dialog[open]')
  await form.locator('input').nth(0).fill('Équipe avant')
  await form.locator('input').nth(1).fill('reprise')
  await form.locator('textarea').fill('Une description persistante')
  await form.locator('button[type=submit]').click()
  await page.locator('a[href="'+route+'"]').click()
  await page.getByRole('heading', { name: 'Today', exact: true }).waitFor(visible)
  await page.locator('.po-nav a[href="/next/workspace/reprise/overview"]').click()
  await page.getByRole('heading', { name: 'Équipe avant', exact: true }).waitFor(visible)
  const old = await (await api.get('/api/workspaces/reprise', {headers})).json()
  assert(old.id && old.slug === 'reprise')
  await page.locator('.po-page-head button').click()
  await form.locator('input').fill('Équipe après')
  await form.locator('button[type=submit]').click()
  await page.getByRole('heading', { name: 'Équipe après', exact: true }).waitFor(visible)
  await page.goto('/workspace/convergence/overview')
  await page.locator('.po-page .po-row-link').filter({ hasText: 'Ws Proof' }).waitFor(visible)
  const paths = await page.locator('.po-shell a[href]').evaluateAll(nodes => nodes.map(n => n.getAttribute('href')))
  assert(paths.length >= 8 && paths.every(p => p.startsWith('/next/')), JSON.stringify(paths))
  evidence.push({ test: 'password, old bookmarks, create and edit workspace, profile links', links: paths })
  // Keep the original UUID in a page beyond the previous hard limit (100).
  for (let i=0; i<102; i++) {
    const result = await api.post('/api/workspaces', {headers, data:{name:'A'+i,slug:'a-'+i}})
    assert.equal(result.status(),201)
  }
  await exec(process.env.PO_TEST_RESTART, [], {timeout: 190000})
  await checkPackage()
  await page.goto('/workspace-selector')
  await page.locator('a[href="'+route+'"]').waitFor(visible)
  const slugs = await page.locator('.po-rows > li .po-row-link').evaluateAll(nodes => nodes.map(n => n.href.split('/').at(-2)))
  assert.equal(new Set(slugs).size,104)
  assert.equal(slugs.length,104)
  assert(slugs.indexOf('reprise') >= 100)
  await page.goto('/workspace/reprise/overview')
  await page.getByRole('heading', { name:'Équipe après', exact: true }).waitFor(visible)
  await page.getByText('Une description persistante', { exact:true }).waitFor(visible)
  const check = await api.post('/auth/login', { data: { email:process.env.PO_TEST_EMAIL, password:process.env.PO_TEST_PASSWORD } })
  const token = (await check.json()).token
  const persisted = await (await api.get('/api/workspaces/reprise', {headers:{Authorization:'Bearer '+token}})).json()
  assert.equal(persisted.id,old.id)
  assert.equal(persisted.name,'Équipe après')
  assert.equal(persisted.description,old.description)
  assert.deepEqual(errors,[])
  assert(scripts.size && [...scripts].every(p => p.startsWith('/next/') && !p.includes('/assets/')), JSON.stringify([...scripts]))
  evidence.push({ test:'package autodetection after restart, persisted edit and paging', id:old.id, total:slugs.length, scripts:[...scripts] })
  console.log(JSON.stringify(evidence))
}
;(async()=>{
  const browser=await chromium.launch({headless:true})
  try { await qualify(browser) } finally { await browser.close() }
})().catch(err=>{console.error(err); process.exitCode=1})
