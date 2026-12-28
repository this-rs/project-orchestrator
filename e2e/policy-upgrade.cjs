'use strict'
// python3 e2e/launch.py --leptos-only node e2e/policy-upgrade.cjs
// #67–69. No credentials, models, consents or provider endpoints are added.
// The built-in provider ID is just a reference in the settings documents.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { basename, join } = require('node:path')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const aliases = '/api/chat/model-aliases', policy = '/api/chat/model-policy'
const project = '/api/projects/ws-proof/llm-roles', other = '/api/projects/policy-other/llm-roles'
const provider = 'claude-code'
const spare = { alias: 'spare', provider, model: 'offline-model' }
const named = { alias: 'short', provider, model: 'local' }
const inherited = { executor: { provider, model: 'existing-pin' } }
const roles = { ...inherited, pilot: { provider, alias: 'short' } }
const off = { mode: 'off', rules: {}, fallback: [], caps: {
  per_task_usd: null, per_run_usd: null, per_task_tokens: null, per_run_tokens: null
} }
const shadow = { mode: 'shadow', rules: { 'runner.simple': 'short' }, fallback: ['short', 'spare'],
  caps: { per_task_usd: 1.5, per_run_usd: 7, per_task_tokens: 4000, per_run_tokens: 9000 } }
const errors = [], writes = []
const button = (scope, name) => scope.getByRole('button', { name, exact: true })
const field = (scope, name) => scope.getByLabel(name, { exact: true })
const pathOf = r => new URL(r.url()).pathname

async function phase(browser, number) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  async function api(path, method = 'GET', data) {
    const response = await context.request.fetch(path, { headers, method, data, maxRedirects: 0 })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    return response.json()
  }
  async function verify(names, local, rules) {
    assert.deepEqual(await api(aliases), names)
    assert.deepEqual(await api(project), local)
    assert.deepEqual(await api(policy), rules)
    assert.deepEqual(await api(other), {})
    assert.deepEqual(await api('/api/chat/roles'), {})
    assert.deepEqual(await api('/api/chat/llm-consents'), [])
  }
  if (!number) {
    await api('/api/projects', 'POST', { name: 'Other project', slug: 'policy-other', profile: 'work' })
    await verify([], {}, off)
    await api(project, 'PUT', inherited)
  } else if (number === 1) {
    await verify([spare, named], roles, shadow)
  } else {
    await verify([spare], {}, off)
  }
  const page = await context.newPage()
  const responses = []
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    const url = new URL(r.url())
    if (url.origin !== baseURL || (r.resourceType() === 'script' && !url.pathname.startsWith('/next/')))
      errors.push('unexpected origin or script')
    if (r.method() !== 'GET' && url.pathname.startsWith('/api/')) writes.push(r.method() + ' ' + url.pathname)
  })
  page.on('response', r => { if ([project, aliases, policy].includes(pathOf(r))) responses.push(r) })
  const section = name => page.locator('section.po-section').filter({ has: page.getByRole('heading', { name, exact: true }) })
  const names = section('Model aliases'), rules = section('Model policy'), local = section('Project roles')
  const form = page.locator('dialog[open]')
  const submit = form.locator('button[type=submit]')
  async function save(path, wanted, status = 200) {
    const sent = page.waitForResponse(r => pathOf(r) === path && r.request().method() === 'PUT')
    await submit.click()
    const result = await sent
    assert.deepEqual(result.request().postDataJSON(), wanted)
    assert.equal(result.status(), status)
    if (status !== 200) {
      await form.getByRole('alert').waitFor()
      return
    }
    await form.waitFor({ state: 'hidden' })
    assert.deepEqual(await result.json(), wanted)
    const after = responses.slice(responses.indexOf(result) + 1)
    const read = after.find(r => pathOf(r) === path && r.request().method() === 'GET')
    assert(read?.ok(), 'missing post-PUT confirmation on ' + path)
    assert.deepEqual(await read.json(), wanted)
    assert.deepEqual(await api(path), wanted)
  }
  async function add() {
    await button(names, 'Add alias').click()
    await field(form, 'Model alias').fill(named.alias)
    await field(form, 'Provider ID').fill(provider)
    await field(form, 'Model').fill(named.model)
  }
  const pilot = form.getByRole('group', { name: 'Chat provider', exact: true })
  const executor = form.getByRole('group', { name: 'Execution provider', exact: true })
  const choose = slug => field(local, 'Project').selectOption(slug)
  const rule = name => field(form, name)
  const caps = ['USD per task', 'USD per run', 'Tokens per task', 'Tokens per run']
  await page.goto('/next/providers')
  if (!number) {
    // Another administrator changed the list while this add form was open.
    await add()
    await api(aliases, 'PUT', [spare])
    await submit.click()
    await form.getByRole('alert').filter({ hasText: 'Settings changed elsewhere' }).waitFor()
    assert.deepEqual(writes, [])
    assert.deepEqual(await api(aliases), [spare])
    await page.reload()
    await add()
    await save(aliases, [spare, named])
    await names.getByText('short', { exact: true }).waitFor()

    await choose('ws-proof')
    await local.getByText(/existing-pin/).waitFor()
    await button(local, 'Edit').click()
    assert.equal(await field(executor, 'Model').inputValue(), 'existing-pin')
    await field(pilot, 'Provider ID').fill(provider)
    await field(pilot, 'Model alias').fill('missing')
    await save(project, { ...inherited, pilot: { provider, alias: 'missing' } }, 400)
    assert.deepEqual(await api(project), inherited)
    await field(pilot, 'Model alias').fill('short')
    await save(project, roles)
    await local.getByText(/Model alias short/).waitFor()
    await choose('policy-other')
    await button(local, 'Edit').click()
    assert.equal(await field(pilot, 'Model alias').inputValue(), '')
    assert.equal(await field(executor, 'Model').inputValue(), '')
    await button(form, 'Cancel').click()

    await button(rules, 'Edit').click()
    await rule('Policy mode').selectOption('shadow')
    await rule('runner.simple').fill('short')
    await rule('Fallback aliases, in order').fill('short, spare')
    await rule(caps[0]).fill('-1')
    const count = writes.length
    await submit.click()
    await form.getByRole('alert').waitFor()
    assert.equal(writes.length, count)
    for (const [i, value] of Object.values(shadow.caps).entries()) await rule(caps[i]).fill(String(value))
    await save(policy, shadow)
    await verify([spare, named], roles, shadow)
  } else {
    await names.getByText('spare', { exact: true }).waitFor()
    await choose('ws-proof')
    if (number === 1) {
      await local.getByText(/Model alias short/).waitFor()
      await button(local, 'Edit').click()
      for (const group of [pilot, executor]) await field(group, 'Provider ID').fill('')
      await field(pilot, 'Model alias').fill('')
      await field(executor, 'Model').fill('')
      await save(project, {})
      await rules.getByText('short → spare', { exact: true }).waitFor()
      await button(rules, 'Edit').click()
      assert.equal(await rule('Policy mode').inputValue(), 'shadow')
      await rule('Policy mode').selectOption('off')
      for (const key of ['runner.simple', 'Fallback aliases, in order', ...caps]) await rule(key).fill('')
      await save(policy, off)
      const short = names.locator('li.po-row').filter({ hasText: 'short' })
      await button(short, 'Edit').click()
      await form.getByRole('checkbox').check()
      await save(aliases, [spare])
      await verify([spare], {}, off)
    } else {
      await rules.getByText('Disabled', { exact: true }).waitFor()
      await button(local, 'Edit').waitFor()
      assert.equal(await names.locator('li.po-row').count(), 1)
      assert.equal(await local.getByText('Inherit (no override)', { exact: true }).count(), 2)
    }
  }
  await context.close()
  assert.deepEqual(errors, [])
}

async function qualify(browser) {
  for (let i = 0; i <= 2; i++) {
    if (i) await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    await phase(browser, i)
  }
  assert.deepEqual(writes, [aliases, project, project, policy, project, policy, aliases].map(path => 'PUT ' + path))
  console.log(JSON.stringify({ client: 'leptos', writes, rejected: 1, restarts: 2 }))
}

assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
assert(basename(env.TMPDIR).startsWith('po-ws-'))
chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
