'use strict'
// python3 e2e/launch.py --leptos-only node e2e/routing-upgrade.cjs
// No provider is registered or contacted. All settings below live in launch.py's
// disposable Obrain. Sessions and pages are recreated after each PO restart.
const assert = require('node:assert/strict')
const { readFileSync, statSync } = require('node:fs')
const { basename, join } = require('node:path')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const globalPath = '/api/chat/routing'
const projectPath = '/api/projects/ws-proof/routing'
const controlPath = '/api/projects/control/routing'
const writes = [], errors = [], verified = []
const button = (root, name) => root.getByRole('button', { name, exact: true })
const builtIn = { mode: 'primary', stage: 'shadow', exploration_epsilon: 0.05, cost_weight: 0.3,
  latency_weight: 0.1, quota_weight: 0.2, demote_after: 20 }
const first = { mode: 'executors_only', stage: 'advisory', primary: { provider: 'fixture-only', alias: 'deep' },
  exploration_epsilon: 0.12, cost_weight: 0.7, latency_weight: 0.35, quota_weight: 0.6, demote_after: 12 }
const local = { ...first, mode: 'full', stage: 'auto', primary: { provider: 'fixture-only', model: 'offline' } }
const revised = { ...first, mode: 'primary', stage: 'shadow', cost_weight: 0 }
const reset = 'Use server defaults'

function isolated() {
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
  assert.match(env.PO_TEST_PROJECT, /^[0-9a-f-]{36}$/)
  assert(basename(env.TMPDIR).startsWith('po-ws-'))
  assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
  assert(readFileSync(env.PO_TEST_RESTART).equals(readFileSync(join(__dirname, 'launch.py'))))
  for (const file of ['po-obrain-base', 'substrate.meta']) {
    assert(statSync(join(env.TMPDIR, 'base', file)).isFile())
  }
}

async function open(browser, seed) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  const api = async (path, method = 'GET', data) => {
    const response = await context.request.fetch(path, { headers, data, method, maxRedirects: 0 })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    return response.json()
  }
  const source = await api('/api/projects/ws-proof')
  assert.equal(source.id, env.PO_TEST_PROJECT)
  assert.equal(source.root_path, join(env.TMPDIR, 'project'))
  if (seed) {
    assert.deepEqual(await api(globalPath), { ...builtIn, scope: 'default' })
    const other = await api('/api/projects', 'POST', { name: 'Control', slug: 'control', profile: 'work' })
    assert(other.id && other.id !== source.id)
  }
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  await page.route(/^https?:/, route => {
    const request = route.request()
    const { origin, pathname } = new URL(request.url())
    if (origin !== baseURL) {
      errors.push('non-local browser request')
      return route.abort()
    }
    if (request.resourceType() === 'script' && !pathname.startsWith('/next/')) errors.push(pathname)
    if (pathname.startsWith('/api/') && !['GET', 'HEAD'].includes(request.method())) {
      writes.push(request.method() + ' ' + pathname)
    }
    return route.continue()
  })
  await page.goto('/next/providers')
  const root = page.locator('[data-routing]')
  const form = page.locator('dialog[open]')
  const field = name => form.getByLabel(name, { exact: true })
  const submit = form.locator('button[type=submit]')
  const scope = async (slug, source, expected) => {
    const select = root.getByLabel('Scope', { exact: true })
    if (await select.inputValue() !== slug) await select.selectOption(slug)
    await root.locator(`[data-routing-project="${slug}"][data-routing-scope="${source}"]` +
      `[data-routing-mode="${expected.mode}"][data-routing-stage="${expected.stage}"]`).waitFor()
    assert.equal(await button(root, reset).count(), source === 'project' ? 1 : 0)
    if (slug && source === 'global') await root.getByText('Inherited from server', { exact: true }).waitFor()
  }
  const edit = async policy => {
    await button(root, 'Edit').click()
    for (const [label, expected] of [['Routing mode', policy.mode], ['Learning stage', policy.stage],
      ['Provider ID', policy.primary?.provider ?? ''], ['Model', policy.primary?.model ?? ''],
      ['Model alias', policy.primary?.alias ?? ''], ['Exploration rate', policy.exploration_epsilon],
      ['Cost weight', policy.cost_weight], ['Latency weight', policy.latency_weight],
      ['Quota weight', policy.quota_weight], ['Decisions before demotion', policy.demote_after]]) {
      assert.equal(await field(label).inputValue(), String(expected), label)
    }
  }
  const save = async (path, expected) => {
    const method = expected ? 'PUT' : 'DELETE'
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url() === baseURL + path && r.request().method() === method),
      submit.click()
    ])
    assert.equal(response.status(), expected ? 200 : 204)
    if (expected) assert.deepEqual(response.request().postDataJSON(), expected)
    await form.waitFor({ state: 'hidden' })
  }
  const check = async (phase, server, override) => {
    const inherited = { ...server, scope: 'global' }
    assert.deepEqual(await api(globalPath), inherited)
    assert.deepEqual(await api(controlPath), inherited)
    assert.deepEqual(await api(projectPath), override ? { ...override, scope: 'project' } : inherited)
    verified.push(phase)
  }
  return { context, root, form, api, field, scope, edit, save, check, submit }
}

async function qualify(browser) {
  const start = await open(browser, true)
  const { field, form, submit, scope, edit, save, check, api } = start
  await scope('', 'default', builtIn)
  await edit(builtIn)
  await field('Routing mode').selectOption(first.mode)
  await field('Learning stage').selectOption(first.stage)
  await field('Provider ID').fill(first.primary.provider)
  await field('Model alias').fill(first.primary.alias)
  await field('Model').fill('ambiguous')
  await submit.click()
  await form.getByRole('alert').waitFor()
  await field('Model').fill('')
  await field('Exploration rate').fill('0.26')
  await submit.click()
  await form.getByRole('alert').filter({ hasText: 'exploration rate' }).waitFor()
  assert.deepEqual(writes, [])
  await field('Exploration rate').fill('0,12')
  await field('Cost weight').fill('0.7')
  await field('Latency weight').fill('0.35')
  await field('Quota weight').fill('0.6')
  await field('Decisions before demotion').fill('12')
  await save(globalPath, first)
  await check('server defaults', first)
  await scope('ws-proof', 'global', first)
  await edit(first)
  await field('Routing mode').selectOption(local.mode)
  await field('Learning stage').selectOption(local.stage)
  await field('Model alias').fill('')
  await field('Model').fill(local.primary.model)
  await save(projectPath, local)
  await check('project override', first, local)
  await scope('control', 'global', first)
  await scope('', 'global', first)
  await edit(first)
  // A concurrent client still writes the old "mixed" spelling. A stale
  // dialog must not overwrite that change after the preflight read.
  const newer = { ...first, cost_weight: 0.42 }
  const concurrent = await api(globalPath, 'PUT', { ...newer, mode: 'mixed' })
  assert.deepEqual(concurrent, { ...newer, scope: 'global' })
  await field('Cost weight').fill('0.8')
  await submit.click()
  await form.waitFor({ state: 'hidden' })
  await check('concurrent legacy edit retained', newer, local)
  assert.deepEqual(writes, ['PUT ' + globalPath, 'PUT ' + projectPath])
  await edit(newer)
  await field('Routing mode').selectOption(revised.mode)
  await field('Learning stage').selectOption(revised.stage)
  await field('Cost weight').fill('0')
  await save(globalPath, revised)
  await check('server change leaves override alone', revised, local)
  await start.context.close()

  await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const reopened = await open(browser, false)
  await reopened.check('override after restart', revised, local)
  await reopened.scope('ws-proof', 'project', local)
  await button(reopened.root, reset).click()
  await button(reopened.form, 'Cancel').click()
  await reopened.edit(local)
  await button(reopened.form, 'Cancel').click()
  await button(reopened.root, reset).click()
  await reopened.save(projectPath)
  await reopened.scope('ws-proof', 'global', revised)
  await reopened.check('override deleted', revised)
  await reopened.context.close()

  await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const final = await open(browser, false)
  await final.check('inheritance after restart', revised)
  await final.scope('ws-proof', 'global', revised)
  await final.edit(revised)
  await button(final.form, 'Cancel').click()
  await final.scope('control', 'global', revised)
  await final.context.close()
  assert.deepEqual(errors, [])
  assert.deepEqual(writes, ['PUT ' + globalPath, 'PUT ' + projectPath, 'PUT ' + globalPath, 'DELETE ' + projectPath])
  console.log(JSON.stringify({ client: 'leptos', verified, writes, restarts: 2 }))
}

isolated()
require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
