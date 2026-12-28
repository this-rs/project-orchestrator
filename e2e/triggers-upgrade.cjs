// Inventory 87/88 on launch.py's disposable Leptos-only installation.
// Both test protocols are inert. No trigger is enabled by these writes.
const assert = require('node:assert/strict')
const { join } = require('node:path')
const { promisify } = require('node:util')
const restart = promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const endpoint = '/api/event-triggers'
const globalName = 'Shared rule'
const title = 'Release reminder'
const editedTitle = 'Revised reminder'
const foreignName = 'Private second rule'
const errors = [], writes = [], evidence = []

const exact = { exact: true }
const byName = (root, name) => root.getByLabel(name, exact)
const button = (root, name) => root.getByRole('button', { name, ...exact })
const names = rows => rows.map(t => t.name).sort()
const address = req => new URL(req.url()).pathname
const row = (page, name) => page.locator('.po-page li.po-row').filter({ has: page.getByText(name, exact) })

function check(actual, expected) {
  for (const [field, value] of Object.entries(expected)) assert.deepEqual(actual[field], value, field)
}

async function login(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  await page.goto('/next/')
  await page.locator('input[type=email]').fill(env.PO_TEST_EMAIL)
  await page.locator('input[type=password]').fill(env.PO_TEST_PASSWORD)
  const [signed] = await Promise.all([
    page.waitForResponse(r => address(r) === '/auth/login'),
    page.locator('button[type=submit]').click(),
  ])
  assert(signed.ok())
  const headers = { Authorization: 'Bearer ' + (await signed.json()).token }
  await page.locator('a[href="/next/workspace/' + env.PO_TEST_WORKSPACE + '/overview"]').waitFor()
  const api = async (path, data) => {
    const method = data ? 'POST' : 'GET'
    const response = await context.request.fetch(path, { method, headers, data })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    const body = await response.text()
    return body ? JSON.parse(body) : undefined
  }
  const scopes = new Map()
  page.on('request', req => {
    const path = address(req)
    if (req.method() !== 'GET' || ![endpoint, '/api/protocols'].includes(path)) return
    const id = new URL(req.url()).searchParams.get('project_id')
    const scope = scopes.get(new URL(req.frame().url()).pathname)
    if (!scope?.allowed.includes(id)) errors.push('unscoped or foreign catalog request: ' + req.url())
    if (path === endpoint) scope?.reads.add(id)
  })
  return { context, page, api, scopes }
}

async function seed(api) {
  const a = { id: env.PO_TEST_PROJECT, name: 'Ws Proof', workspace: env.PO_TEST_WORKSPACE }
  const b = await api('/api/projects', { name: 'Other project', slug: 'trigger-other', profile: 'work' })
  b.workspace = 'trigger-other'
  for (const [slug, members] of [[b.workspace, [b]], ['trigger-both', [a, b]]]) {
    await api('/api/workspaces', { slug, name: slug })
    for (const member of members) await api('/api/workspaces/' + slug + '/projects', { project_id: member.id })
  }
  for (const project of [a, b]) {
    project.protocol = await api('/api/protocols', {
      project_id: project.id, name: 'Protocol for ' + project.name,
      states: [{ name: 'begin', state_type: 'start' }, { name: 'end', state_type: 'terminal' }],
      transitions: [{ from_state: 'begin', to_state: 'end', trigger: 'finish' }],
    })
    assert(project.protocol.id)
  }
  const shared = await api(endpoint, { name: globalName, enabled: false, protocol_id: a.protocol.id })
  const other = { name: foreignName, enabled: false, project_scope: b.id, protocol_id: b.protocol.id }
  other.id = (await api(endpoint, other)).id
  const original = {
    name: title, protocol_id: a.protocol.id, project_scope: a.id, enabled: false, cooldown_secs: 90,
    entity_type_pattern: 'task', action_pattern: 'updated', payload_conditions: { status: ['completed'], source: 'fixture' },
  }
  const changes = { name: editedTitle, cooldown_secs: 0, action_pattern: null, payload_conditions: null }
  return { a, b, shared, other, original, changes }
}

async function readBack(api, f, expected) {
  const detail = await api(endpoint + '/' + f.id)
  check(detail, { ...expected, id: f.id })
  for (const project of [f.a, f.b]) {
    const scoped = await api(endpoint + '?project_id=' + project.id)
    const own = project === f.a ? { ...expected, id: f.id } : f.other
    assert.deepEqual(names(scoped), [own.name, globalName].sort())
    check(scoped.find(t => t.id === own.id), own)
    check(scoped.find(t => t.id === f.shared.id), { name: globalName, enabled: false, project_scope: null })
  }
}

async function open(client, slug, members, expected) {
  const { page } = client
  const allowed = members.map(p => p.id).sort()
  const reads = new Set()
  const path = '/next/workspace/' + slug + '/triggers/manage'
  client.scopes.set(path, { allowed, reads })
  await page.goto(path)
  await row(page, globalName).waitFor()
  const labels = await page.locator('.po-page .po-row-title').allTextContents()
  assert.deepEqual(labels.map(s => s.trim()).sort(), [globalName, ...expected].sort())
  assert.deepEqual([...reads].sort(), allowed)
  await row(page, globalName).getByText('Global (cross-project)', exact).waitFor()
  evidence.push({ slug, projects: allowed, titles: labels })
}

async function verifyForm(page, f, expected) {
  const current = row(page, expected.name)
  await current.getByText('Disabled', exact).waitFor()
  await current.getByText(f.a.name, exact).waitFor()
  await current.getByText('task · ' + (expected.action_pattern || '*'), exact).waitFor()
  await button(current, 'Edit').click()
  const form = page.locator('dialog[open]')
  await form.getByText(f.a.protocol.name + ' · ' + f.a.name, exact).waitFor()
  assert.equal(await form.locator('select').count(), 1, 'protocol must be immutable')
  assert.equal(await byName(form, 'Project').inputValue(), f.a.id)
  assert.equal(await byName(form, 'Name').inputValue(), expected.name)
  assert.equal(await byName(form, 'Entity type').inputValue(), expected.entity_type_pattern)
  assert.equal(await byName(form, 'Event action').inputValue(), expected.action_pattern || '')
  assert.equal(await byName(form, 'Cooldown in seconds').inputValue(), String(expected.cooldown_secs))
  assert.deepEqual(JSON.parse(await byName(form, 'Conditions (JSON)').inputValue() || 'null'), expected.payload_conditions)
  assert.equal(await form.locator('input[type=checkbox]').isChecked(), false)
}

async function save(page, f, editing, trace) {
  const form = page.locator('dialog[open]')
  if (!editing) {
    await button(page, 'New trigger').click()
    const protocols = byName(form, 'Protocol')
    const projects = byName(form, 'Project')
    await protocols.selectOption(f.a.protocol.id)
    await projects.selectOption(f.a.id)
    assert.equal(await form.locator('option[value="' + f.b.protocol.id + '"],option[value="' + f.b.id + '"]').count(), 0)
    await byName(form, 'Entity type').fill('task')
  }
  const data = editing ? f.changes : f.original
  await byName(form, 'Name').fill(data.name)
  await byName(form, 'Event action').fill(data.action_pattern || '')
  await byName(form, 'Cooldown in seconds').fill(String(data.cooldown_secs))
  await byName(form, 'Conditions (JSON)').fill(data.payload_conditions ? JSON.stringify(data.payload_conditions) : '')
  const method = editing ? 'PUT' : 'POST'
  const path = editing ? endpoint + '/' + f.id : endpoint
  const start = trace.length
  const [saved] = await Promise.all([
    page.waitForResponse(r => r.request().method() === method && address(r) === path),
    form.locator('button[type=submit]').click(),
  ])
  assert(saved.ok())
  assert.deepEqual(saved.request().postDataJSON(), data)
  if (editing) assert.equal((await saved.json()).ok, true)
  else {
    const created = await saved.json()
    check(created, data)
    assert(created.id)
    f.id = created.id
  }
  await page.getByText('Trigger saved and verified.', exact).waitFor()
  await form.waitFor({ state: 'hidden' })
  await row(page, data.name).waitFor()
  const detail = endpoint + '/' + f.id
  const methods = trace.slice(start).filter(r => address(r) === detail || r.method() !== 'GET').map(r => r.method())
  assert.deepEqual(methods, editing ? ['GET', 'PUT', 'GET'] : ['POST', 'GET'])
}

async function run(browser) {
  let f
  for (const phase of ['create', 'edit', 'reopen']) {
    if (f) await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    const client = await login(browser)
    const { page, context, api } = client
    const trace = []
    page.on('request', r => {
      if (!address(r).startsWith(endpoint)) return
      trace.push(r)
      if (r.method() !== 'GET') writes.push(r.method() + ' ' + address(r))
    })
    if (!f) f = await seed(api)
    const revised = { ...f.original, ...f.changes }
    const before = phase === 'reopen' ? revised : f.original
    if (phase !== 'create') await readBack(api, f, before)
    await open(client, f.a.workspace, [f.a], phase === 'create' ? [] : [before.name])
    if (phase !== 'create') await verifyForm(page, f, before)
    if (phase !== 'reopen') await save(page, f, phase === 'edit', trace)
    const after = phase === 'create' ? f.original : revised
    await readBack(api, f, after)
    await open(client, f.b.workspace, [f.b], [foreignName])
    await open(client, 'trigger-both', [f.a, f.b], [after.name, foreignName])
    await context.close()
    assert.deepEqual(errors, [])
  }
  assert.deepEqual(writes, ['POST ' + endpoint, 'PUT ' + endpoint + '/' + f.id])
  console.log(JSON.stringify({ test: 'trigger editor', writes, evidence, restarts: 2 }))
}

;(async () => {
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  assert.equal(new URL(baseURL).hostname, '127.0.0.1')
  assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
  const browser = await require('playwright').chromium.launch({ executablePath: env.PO_CHROMIUM || undefined })
  try { await run(browser) } finally { await browser.close() }
})().catch(error => { console.error(error); process.exitCode = 1 })
