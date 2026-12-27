'use strict'
// python3 e2e/launch.py --leptos-only node e2e/chat-policy-upgrade.cjs
// #15 and #16 both update live defaults. Only restart proves persistence.
// Operate exclusively on the launcher's temporary server. No grant, session,
// path or CLI changes. Only deny synthetic tool names and turn updates off.
const assert = require('node:assert/strict')
const { lstatSync, readFileSync, realpathSync } = require('node:fs')
const { basename, join } = require('node:path')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const { chromium } = require('playwright')
const { env } = process
const baseURL = env.PO_TEST_URL
const config = '/api/chat/config', permissions = config + '/permissions'
const writes = [], errors = [], reads = []
const markers = ['FixtureRemoteOne', 'FixtureLocalOne', 'FixtureRemoteTwo', 'FixtureLocalTwo']
const button = (root, name) => root.getByRole('button', { name, exact: true })
const pathOf = r => new URL(r.url()).pathname
const rules = ({ mode, allowed_tools, disallowed_tools }) => ({ mode, allowed_tools, disallowed_tools })
const projection = state => ({ ...rules(state), default_model: state.default_model })

function isolated() {
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
  assert.match(env.PO_TEST_PROJECT, /^[0-9a-f-]{36}$/)
  assert(basename(env.TMPDIR).startsWith('po-ws-'))
  assert.equal(realpathSync(env.TMPDIR), env.TMPDIR)
  assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
  assert(readFileSync(env.PO_TEST_RESTART).equals(readFileSync(join(__dirname, 'launch.py'))))
  for (const file of ['config.yaml', 'base/po-obrain-base', 'base/substrate.meta'])
    assert(lstatSync(join(env.TMPDIR, file)).isFile())
}

function checkDisk(count) {
  // Never emit any part of the launcher's config, even on failure.
  const path = join(env.TMPDIR, 'config.yaml')
  assert(lstatSync(path).isFile())
  const text = readFileSync(path, 'utf8')
  markers.forEach((name, i) => assert.equal(text.includes(name), i < count, name))
  assert(!text.includes('FixtureStale'))
}

async function phase(browser, number, expected) {
  isolated()
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  async function api(path, data) {
    const method = data ? 'PUT' : 'GET'
    const response = await context.request.fetch(path, { headers, method, data, maxRedirects: 0 })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    return response.json()
  }
  const project = await api('/api/projects/ws-proof')
  assert.equal(project.id, env.PO_TEST_PROJECT)
  assert.equal(project.root_path, join(env.TMPDIR, 'project'))
  if (!number) {
    expected = await api(config)
    assert.equal(expected.mode, 'default')
    assert.deepEqual(expected.disallowed_tools, [])
    assert.deepEqual(expected.allowed_tools, ['mcp__project-orchestrator__*'])
    assert.equal(expected.process_path, null)
    assert.equal(expected.claude_cli_path, null)
    assert.equal(expected.auto_update_cli, false)
    assert(expected.default_model)
  }
  async function verify() {
    assert.deepEqual(await api(permissions), projection(expected))
    assert.deepEqual(await api(config), expected)
    assert.deepEqual(await api('/api/chat/llm-consents'), [])
    assert.equal((await api('/api/chat/sessions?workspace_slug=convergence&offset=0&limit=50')).total, 0)
    checkDisk(expected.disallowed_tools.length)
  }
  await verify()
  const page = await context.newPage()
  const responses = []
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    const url = new URL(r.url())
    if (url.origin !== baseURL || (r.resourceType() === 'script' && !url.pathname.startsWith('/next/')))
      errors.push('unexpected origin or script')
    if (r.method() !== 'GET' && url.pathname.startsWith('/api/')) writes.push(r.method() + ' ' + url.pathname)
  })
  page.on('response', r => { if ([permissions, config].includes(pathOf(r))) responses.push(r) })
  const section = name => page.locator('section.po-section').filter({
    has: page.getByRole('heading', { name, exact: true })
  })
  const access = section('Chat permissions'), server = section('Chat configuration')
  const form = page.locator('dialog[open]')
  const field = name => form.getByLabel(name, { exact: true })
  const deny = field('Blocked tools'), allow = field('Allowed tools')
  const mode = field('Permission mode')
  const updates = field('Automatically update the application')
  const submit = button(form, 'Save')
  async function open(where) {
    await button(where, 'Edit').click()
    await mode.waitFor()
    assert.equal(await mode.inputValue(), expected.mode)
    assert.equal(await deny.inputValue(), expected.disallowed_tools.join('\n'))
    assert.equal(await allow.inputValue(), expected.allowed_tools.join('\n'))
    assert.equal(await updates.count(), where === server ? 1 : 0)
    if (where === server) {
      assert.equal(await updates.isChecked(), expected.auto_update_app)
      assert.equal(await field('Automatically update the CLI').isChecked(), expected.auto_update_cli)
      assert.equal(await field('Server process PATH').inputValue(), '')
      assert.equal(await field('Claude CLI path').inputValue(), '')
    }
  }
  async function verifyView() {
    await access.getByText(expected.mode, { exact: true }).waitFor()
    await server.getByText(expected.default_model, { exact: true }).waitFor()
    if (expected.disallowed_tools.length)
      await access.getByText(expected.disallowed_tools.join(', '), { exact: true }).waitFor()
  }
  await page.goto('/next/settings')
  await verifyView()
  reads.push({ afterRestart: number, blocked: expected.disallowed_tools.length, autoUpdate: expected.auto_update_app })
  if (number === 2) {
    await open(server)
    await submit.click()
    await form.waitFor({ state: 'hidden' })
    await verify()
  } else {
    const where = number ? server : access
    const path = number ? config : permissions
    const method = number ? 'PATCH' : 'PUT'
    // The full replacement and the partial patch must both detect a second
    // administrator changing the same live policy while the editor is open.
    await open(where)
    await deny.fill('FixtureStale')
    expected = { ...expected, disallowed_tools: markers.slice(0, number * 2 + 1) }
    assert.deepEqual(await api(permissions, rules(expected)), rules(expected))
    const offset = responses.length
    await submit.click()
    await form.getByRole('alert').filter({ hasText: 'Settings changed elsewhere' }).waitFor()
    assert(responses.slice(offset).some(r => pathOf(r) === path && r.request().method() === 'GET' && r.ok()))
    assert.equal(writes.length, number)
    await verify()
    await page.reload()
    await verifyView()
    await open(where)
    const disallowed_tools = markers.slice(0, number * 2 + 2)
    await deny.fill(disallowed_tools.join('\n'))
    let data
    if (!number) {
      await mode.selectOption('plan')
      await allow.fill('')
      data = { mode: 'plan', allowed_tools: [], disallowed_tools }
    } else {
      data = { disallowed_tools }
      if (expected.auto_update_app) {
        await updates.uncheck()
        data.auto_update_app = false
      }
    }
    expected = { ...expected, ...data }
    const start = responses.length
    const sent = page.waitForResponse(r => r.request().method() === method && pathOf(r) === path)
    await submit.click()
    const reply = await sent
    assert.deepEqual(reply.request().postDataJSON(), data)
    assert.equal(reply.status(), 200)
    assert.deepEqual(await reply.json(), number ? expected : data)
    await form.waitFor({ state: 'hidden' })
    const sequence = responses.slice(start).filter(r => pathOf(r) === path)
    assert.deepEqual(sequence.slice(0, 3).map(r => r.request().method()), ['GET', method, 'GET'])
    assert.deepEqual(await sequence[2].json(), number ? expected : projection(expected))
    await verifyView()
    await verify()
  }
  await context.close()
  assert.deepEqual(errors, [])
  return expected
}

async function qualify(browser) {
  let state
  for (let i = 0; i <= 2; i++) {
    if (i) await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    state = await phase(browser, i, state)
  }
  assert.equal(state.auto_update_app, false)
  assert.deepEqual(writes, ['PUT ' + permissions, 'PATCH ' + config])
  console.log(JSON.stringify({ client: 'leptos', writes, conflicts: 2, reads, restarts: 2 }))
}

isolated()
chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
