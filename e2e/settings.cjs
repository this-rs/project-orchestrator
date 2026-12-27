// Fresh authenticated Obrain only. The registered model endpoint is loopback-only,
// receives no chat content, and has no credential or grant.
const assert = require('node:assert/strict')
const { createServer } = require('node:http')
const { once } = require('node:events')
const { chromium } = require('playwright')
const { promisify } = require('node:util')
const exec = promisify(require('node:child_process').execFile)

const baseURL = process.env.PO_TEST_URL
assert.equal(process.env.PO_ISOLATED_OBRAIN, '1')
assert.equal(new URL(baseURL).hostname, '127.0.0.1')
const visible = { timeout: 30000 }
const errors = []

async function open(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  await page.goto('/next/')
  await page.locator('input[type=email]').fill(process.env.PO_TEST_EMAIL)
  await page.locator('input[type=password]').fill(process.env.PO_TEST_PASSWORD)
  const login = page.waitForResponse(r => r.url().endsWith('/auth/login'))
  await page.locator('button[type=submit]').click()
  const auth = await login
  assert(auth.ok(), 'login failed')
  const headers = { Authorization: 'Bearer ' + (await auth.json()).token }
  await page.locator('a[href="/next/workspace/convergence/overview"]').waitFor(visible)
  async function get(path) {
    const response = await context.request.get('/api/chat/' + path, { headers })
    assert(response.ok(), path + ' gave ' + response.status())
    return response.json()
  }
  // React used PUT for a partial edit. Keep its request separate from the
  // Leptos PATCH so the latter cannot mask a broken compatibility route.
  async function legacyRename(id, label) {
    const path = 'providers/' + encodeURIComponent(id)
    const previous = await get(path)
    assert.equal(previous.id, id)
    assert.notEqual(previous.label, label)
    const response = await context.request.put('/api/chat/' + path, {
      headers, data: { label }, maxRedirects: 0
    })
    assert.equal(response.status(), 200)
    const expected = { ...previous, label }
    assert.deepEqual(await response.json(), { ...expected, consents_invalidated: false })
    assert.deepEqual(await get(path), expected)
    return expected
  }
  return { page, context, get, legacyRename }
}

async function submit(page, method, path) {
  const form = page.locator('dialog[open]')
  const response = page.waitForResponse(r => new URL(r.url()).pathname === '/api/chat/' + path && r.request().method() === method)
  await form.locator('button[type=submit]').click()
  const sent = await response
  assert(sent.ok(), method + ' ' + path + ' gave ' + sent.status())
  await form.waitFor({ state: 'hidden' })
  return sent.request().postDataJSON()
}

async function qualify(browser, base_url) {
  const { page, context, get } = await open(browser)
  const id = 'local-proof'
  const form = page.locator('dialog[open]')
  const fields = form.locator('input')
  const section = name => page.locator('section.po-section').filter({ has: page.getByRole('heading', { name, exact: true }) })
  const row = page.locator('li.po-row').filter({ hasText: id })
  await page.goto('/next/settings')
  await page.locator('a[href="/next/providers"]').click()
  await section('Configured providers').getByRole('button', { name: 'Create' }).click()
  await fields.nth(0).fill('Local test engine')
  await fields.nth(1).fill(id)
  await fields.nth(2).fill(base_url + '?test=1')
  await fields.nth(3).fill('fixture')
  await form.locator('button[type=submit]').click()
  await form.locator('[role=alert]').waitFor(visible)
  await fields.nth(2).fill(base_url)
  const created = await submit(page, 'POST', 'providers')
  assert.deepEqual(created, {
    id, kind: 'openai_compatible', base_url, label: 'Local test engine', default_model: 'fixture',
  })
  await row.getByText('Consent required outside projects', { exact: true }).waitFor(visible)
  await row.getByRole('button', { name: 'Edit', exact: true }).click()
  assert.equal(await fields.count(), 2)
  await fields.nth(0).fill('Local engine revised')
  await fields.nth(1).fill('fixture-v2')
  const patch = await submit(page, 'PATCH', 'providers/' + id)
  assert.deepEqual(patch, { label: 'Local engine revised', default_model: 'fixture-v2' })
  await row.getByText('Local engine revised', { exact: true }).waitFor(visible)
  await section('Server defaults').getByRole('button', { name: 'Edit' }).click()
  await form.locator('select').nth(1).selectOption(id)
  const roles = await submit(page, 'PUT', 'roles')
  assert.equal(roles.executor.provider, id)
  assert.deepEqual(await get('roles'), roles)
  assert.deepEqual(await get('llm-consents'), [])
  await page.locator('a[href="/next/settings"]').click()
  const automatic = section('My automatic model selection')
  await automatic.getByRole('button', { name: 'Edit' }).click()
  await form.getByRole('checkbox', { name: id + ' · fixture-v2' }).check()
  const pool = await submit(page, 'PUT', 'auto-models')
  assert.deepEqual(pool, { models: [{ provider: id, model: 'fixture-v2' }] })
  await automatic.getByText(id + ' · fixture-v2', { exact: true }).waitFor(visible)
  const previous = await get('delegation-limits')
  const max_live_children = previous.min_live_children === previous.max_live_children
    ? previous.min_live_children + 1 : previous.min_live_children
  assert(max_live_children <= previous.max_live_children_ceiling)
  await section('Server defaults').getByRole('button', { name: 'Edit' }).click()
  await fields.fill(String(max_live_children))
  const limit = await submit(page, 'PUT', 'delegation-limits')
  assert.deepEqual(limit, { max_live_children })
  await context.close()

  await exec(process.env.PO_TEST_RESTART, [], { timeout: 190000 })
  const after = await open(browser)
  const listing = await after.get('providers')
  const restored = listing.providers.find(p => p.id === id)
  assert.equal(restored.label, patch.label)
  assert.equal(restored.allowed_for_project, false)
  assert.deepEqual(await after.get('llm-consents'), [])
  assert.deepEqual(await after.get('roles'), roles)
  assert.deepEqual(await after.get('auto-models'), { ...pool, all_available: false })
  assert.equal((await after.get('delegation-limits')).max_live_children, max_live_children)
  await after.page.goto('/next/settings')
  await after.page.getByText(id + ' · fixture-v2', { exact: true }).waitFor(visible)
  await after.page.locator('a[href="/next/providers"]').click()
  await after.page.locator('li.po-row').getByText(patch.label, { exact: true }).waitFor(visible)
  const updated = await after.legacyRename(id, 'Legacy edit after Leptos')
  assert.equal(updated.default_model, patch.default_model)
  await after.context.close()
  await exec(process.env.PO_TEST_RESTART, [], { timeout: 190000 })
  const reopened = await open(browser)
  assert.deepEqual(await reopened.get('providers/' + id), updated)
  assert.deepEqual(await reopened.get('roles'), roles)
  assert.deepEqual(await reopened.get('auto-models'), { ...pool, all_available: false })
  assert.deepEqual(await reopened.get('llm-consents'), [])
  const instances = (await reopened.get('providers')).providers.filter(p => p.id === id)
  assert.equal(instances.length, 1)
  assert.equal(instances[0].allowed_for_project, false)
  await reopened.page.goto('/next/providers')
  const instance = reopened.page.locator('li.po-row').filter({ hasText: id })
  await instance.getByText(updated.label, { exact: true }).waitFor(visible)
  assert.equal(await instance.getByText(patch.label, { exact: true }).count(), 0)
  await reopened.context.close()
  assert.deepEqual(errors, [])
}

;(async () => {
  const writes = []
  const endpoint = createServer((req, res) => {
    if (req.method !== 'GET' && req.method !== 'HEAD') writes.push(req.method)
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ data: [] }))
  })
  endpoint.listen(0, '127.0.0.1')
  await once(endpoint, 'listening')
  try {
    const browser = await chromium.launch({ headless: true })
    try { await qualify(browser, 'http://127.0.0.1:' + endpoint.address().port + '/v1') }
    finally { await browser.close() }
  } finally { endpoint.close() }
  assert.deepEqual(writes, [], 'configuring an instance must never start a generation')
  console.log(JSON.stringify({ test: 'provider, roles, personal models and delegation limits after restart',
    grants: 0, modelWrites: 0, restarts: 2, providerEdits: ['PATCH (Leptos)', 'PUT (legacy HTTP)'] }))
})().catch(err => { console.error(err); process.exitCode = 1 })
