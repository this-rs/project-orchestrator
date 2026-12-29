// Fresh authenticated Obrain only. The registered model endpoint is loopback-only and
// receives no chat content: the trial that ends the form asks it for one call of a tool,
// and nothing else ever starts a generation. Its key goes to the vault and to it alone.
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
  return { page, context, get }
}

const KEY = 'sk-only-for-this-test'
const PASSPHRASE = 'a long enough passphrase'

async function submit(page, method, path) {
  const form = page.locator('dialog[open]')
  const response = page.waitForResponse(r => new URL(r.url()).pathname === '/api/' + path && r.request().method() === method)
  await form.locator('button[type=submit]').click()
  const sent = await response
  assert(sent.ok(), method + ' ' + path + ' gave ' + sent.status())
  await form.waitFor({ state: 'hidden' })
  return sent.request().postDataJSON()
}

async function qualify(browser, base_url, asked) {
  const { page, context, get } = await open(browser)
  const id = 'local-proof'
  const form = page.locator('dialog[open]')
  const field = name => form.getByLabel(name, { exact: true })
  const section = name => page.locator('section.po-section').filter({ has: page.getByRole('heading', { name, exact: true }) })

  // The vault is made, and locked: the form that needs it opens it.
  await page.goto('/next/vault')
  await page.getByLabel('Passphrase', { exact: true }).fill(PASSPHRASE)
  await page.getByLabel('Confirm passphrase', { exact: true }).fill(PASSPHRASE)
  await page.getByRole('button', { name: 'Create vault' }).click()
  await page.getByRole('button', { name: 'Lock now' }).click()
  await page.locator('.po-door input[type=password]').waitFor(visible)

  await page.goto('/next/settings')
  await page.locator('a[href="/next/providers"]').click()
  await page.getByRole('button', { name: 'Add a provider' }).click()
  await form.locator('.po-presets button').filter({ hasText: 'OpenAI-compatible' }).click()
  await field('Display name').fill('Local test engine')
  await field('Base URL').fill(base_url.replace('://', '://somebody:secret@'))
  await field('API key').fill(KEY)
  await form.locator('summary').click()
  await field('Identifier').fill(id)
  await field('Default model').fill('fixture')
  await form.locator('button[type=submit]').click()
  await form.locator('[role=alert]').first().waitFor(visible)
  assert.equal(asked.length, 0, 'nothing is asked of an address that is refused')
  await field('Base URL').fill(base_url)
  await form.getByLabel('Vault passphrase', { exact: true }).fill(PASSPHRASE)
  const created = await submit(page, 'POST', 'chat/providers')
  assert.deepEqual(created, {
    id, kind: 'openai_compatible', base_url, label: 'Local test engine', default_model: 'fixture',
    cost_source: 'unknown', credential_ref: 'vault:' + id,
  })
  await page.waitForURL('**/next/providers/' + id + '**')
  await page.getByText('The connection works.', { exact: true }).waitFor(visible)
  const trial = asked.length
  assert(trial > 0 && asked.every(it => it.tools.length === 1), 'one tool is lent to try it')
  assert.equal(new URL(page.url()).search, '', 'an address that one comes back to tries nothing again')

  // Nobody lets their content go there before a person says so.
  assert.deepEqual(await get('llm-consents'), [])
  const permissions = section('Project permissions')
  await permissions.getByText('No project may send content to Local test engine yet', { exact: false }).waitFor(visible)
  await permissions.getByRole('button', { name: 'Choose projects' }).click()
  await form.getByLabel('Conversations outside any project').check()
  const given = await submit(page, 'PUT', 'chat/providers/' + id + '/consents')
  assert.deepEqual(given, { origin: new URL(base_url).origin, outside: true })
  await permissions.locator('li.po-row').waitFor(visible)
  assert.equal((await get('llm-consents'))[0].valid, true)
  await permissions.locator('li.po-row button[aria-haspopup=menu]').click()
  await permissions.getByRole('menuitem', { name: 'Withdraw' }).click()
  await permissions.locator('li.po-row').waitFor({ state: 'hidden' })
  assert.deepEqual(await get('llm-consents'), [])

  await page.getByRole('button', { name: 'Edit', exact: true }).first().click()
  await field('Display name').fill('Local engine revised')
  await field('Default model').selectOption('fixture-v2')
  const patch = await submit(page, 'PATCH', 'chat/providers/' + id)
  assert.deepEqual(patch, { label: 'Local engine revised', default_model: 'fixture-v2' })
  await page.getByRole('heading', { name: 'Local engine revised', exact: true }).waitFor(visible)
  const written = page.waitForResponse(r => r.url().endsWith('/api/chat/roles') && r.request().method() === 'PUT')
  await page.getByLabel('Delegated tasks').click()
  assert((await written).ok())
  await page.getByLabel('Delegated tasks').and(page.locator(':checked')).waitFor(visible)
  const roles = await get('roles')
  assert.equal(roles.executor.provider, id)
  await page.locator('a[href="/next/providers"]').first().click()
  const row = page.locator('li.po-row').filter({ hasText: 'Local engine revised' })
  await row.getByText('Connected', { exact: true }).waitFor(visible)
  assert.equal(asked.length, trial, 'configuring an instance never starts a generation')
  await page.goto('/next/settings')
  const automatic = section('My automatic model selection')
  await automatic.getByRole('button', { name: 'Edit' }).click()
  await form.getByRole('checkbox', { name: id + ' · fixture-v2' }).check()
  const pool = await submit(page, 'PUT', 'chat/auto-models')
  assert.deepEqual(pool, { models: [{ provider: id, model: 'fixture-v2' }] })
  await automatic.getByText(id + ' · fixture-v2', { exact: true }).waitFor(visible)
  const previous = await get('delegation-limits')
  const max_live_children = previous.min_live_children === previous.max_live_children
    ? previous.min_live_children + 1 : previous.min_live_children
  assert(max_live_children <= previous.max_live_children_ceiling)
  await section('Server defaults').getByRole('button', { name: 'Edit' }).click()
  await form.locator('input').fill(String(max_live_children))
  const limit = await submit(page, 'PUT', 'chat/delegation-limits')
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
  await after.context.close()
  assert.deepEqual(errors, [])
}

;(async () => {
  const asked = []
  const endpoint = createServer((req, res) => {
    let body = ''
    req.on('data', part => { body += part })
    req.on('end', () => {
      const answers = (status, says) => {
        res.writeHead(status, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify(says))
      }
      if (req.headers.authorization !== 'Bearer ' + KEY) return answers(401, { error: { message: 'no' } })
      if (req.method === 'GET') return answers(200, { data: ['fixture', 'fixture-v2'].map(id => ({ id, object: 'model' })) })
      const wanted = JSON.parse(body)
      asked.push(wanted)
      const call = { index: 0, id: 'call', type: 'function', function: { name: wanted.tools[0].function.name, arguments: '{}' } }
      if (!wanted.stream) {
        const message = { role: 'assistant', content: null, tool_calls: [call] }
        return answers(200, { id: 'x', object: 'chat.completion', model: wanted.model, choices: [{ index: 0, message, finish_reason: 'tool_calls' }] })
      }
      const part = (delta, finish_reason = null) => 'data: ' + JSON.stringify({
        id: 'x', object: 'chat.completion.chunk', model: wanted.model, choices: [{ index: 0, delta, finish_reason }],
      }) + '\n\n'
      res.writeHead(200, { 'Content-Type': 'text/event-stream' })
      res.end(part({ role: 'assistant', tool_calls: [call] }) + part({}, 'tool_calls') + 'data: [DONE]\n\n')
    })
  })
  endpoint.listen(0, '127.0.0.1')
  await once(endpoint, 'listening')
  let trial
  try {
    const browser = await chromium.launch({ headless: true })
    try { await qualify(browser, 'http://127.0.0.1:' + endpoint.address().port + '/v1', asked) }
    finally { await browser.close() }
    trial = asked.length
  } finally { endpoint.close() }
  console.log(JSON.stringify({ test: 'vault, provider, permissions, roles, personal models and delegation limits after restart', trial }))
})().catch(err => { console.error(err); process.exitCode = 1 })
