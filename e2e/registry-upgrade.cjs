'use strict'
// python3 e2e/launch.py --leptos-only node e2e/registry-upgrade.cjs
// #70–71. One disposable server, no registry search or remote import.
const assert = require('node:assert/strict')
const { basename, join } = require('node:path')
const { promisify } = require('node:util')
const restart = promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const endpoint = '/api/registry'
const route = '/workspace/registry-proof/skills/manage'
const publishLabel = 'Publish to local registry'
const localLabel = 'Local registry'
const name = 'Typed boundary'
const text = 'Keep the scope.'
const source = { name: 'Source', slug: 'registry-source' }
const target = { name: 'Target', slug: 'registry-target' }
const urlPath = r => new URL(r.url()).pathname
const exact = name => ({ name, exact: true })
const field = (root, name) => root.getByLabel(name, { exact: true })
const button = (root, name) => root.getByRole('button', exact(name))
const dialog = (page, name) => page.getByRole('dialog', exact(name))
const save = root => root.locator('button[type=submit]')
const skill = project => '/api/skills/' + project.skill
const entry = () => endpoint + '/' + published.id
const writes = [], requests = [], reads = [], errors = []
let published

async function session(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  const api = async (path, data, method = data ? 'POST' : 'GET') => {
    const response = await context.request.fetch(path, { method, data, headers, maxRedirects: 0 })
    assert(response.ok(), path + ' gave ' + response.status())
    const body = await response.text()
    return body ? JSON.parse(body) : undefined
  }
  const page = await context.newPage()
  page.on('pageerror', () => errors.push('page error'))
  page.on('request', r => {
    const url = new URL(r.url())
    if (r.resourceType() === 'script' && !url.pathname.startsWith('/next/')) errors.push('legacy script')
    if (!url.pathname.startsWith(endpoint)) return
    if (url.origin !== baseURL || url.pathname === endpoint + '/search') errors.push('non-local lookup')
    if (r.method() !== 'GET') requests.push(r.method() + ' ' + url.pathname)
  })
  return { context, page, api }
}

async function setup(api) {
  await api('/api/workspaces', { name: 'Registry', slug: 'registry-proof' })
  for (const project of [source, target]) {
    const { name, slug } = project
    project.id = (await api('/api/projects', { name, slug, profile: 'work' })).id
    assert(project.id)
    await api('/api/workspaces/registry-proof/projects', { project_id: project.id })
  }
  assert.notEqual(source.id, target.id)
  source.skill = (await api('/api/skills', { name, project_id: source.id })).id
  await api(skill(source), { status: 'active' }, 'PUT')
  source.note = (await api('/api/notes', { project_id: source.id, note_type: 'gotcha', content: text })).id
  await api(skill(source) + '/members', { entity_type: 'note', entity_id: source.note })
}

async function send(page, form, number, path, body, status) {
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method() === 'POST' && urlPath(r) === path), save(form).click()
  ])
  assert.equal(response.status(), status, path)
  assert.deepEqual(response.request().postDataJSON(), body)
  writes.push({ number, method: 'POST', path, status, body })
  return response.ok() ? response.json() : undefined
}

async function invalid(form, message) {
  const before = requests.length
  await save(form).click()
  await form.getByRole('alert').filter({ hasText: message }).waitFor()
  assert.equal(requests.length, before, 'invalid form sent a registry request')
}

async function preview(form) {
  const region = form.getByRole('region', exact('Package preview'))
  await region.locator('summary').click()
  const data = JSON.parse(await region.locator('pre').textContent())
  assert.equal(data.skill.name, name)
  assert.equal(data.metadata.source_project, source.name)
  assert.equal(data.notes.length, 1)
  assert.equal(data.notes[0].content, text)
  assert(data.signature?.content_hash && data.signature?.source_did)
  return data
}

async function list(page, project) {
  await page.goto(route)
  assert.equal(urlPath(page), '/next' + route)
  await field(page.locator('.po-page'), 'All projects').selectOption(project.id)
  const rows = page.locator('.po-page li.po-row')
  if (project.skill) {
    await rows.getByText(name, { exact: true }).waitFor()
    await rows.getByText(project.name, { exact: true }).waitFor()
    await rows.getByText(project === source ? 'Active' : 'Imported', { exact: true }).waitFor()
  } else await page.getByText('No skills yet', { exact: true }).waitFor()
  assert.equal(await rows.count(), project.skill ? 1 : 0)
  return rows
}

async function publish({ page, api }) {
  const rows = await list(page, source)
  await rows.locator('button.po-row-menu').click()
  await page.getByRole('menuitem', exact(publishLabel)).click()
  const form = dialog(page, publishLabel)
  const data = await preview(form)
  await invalid(form, 'I have reviewed this package')
  await form.getByRole('checkbox').check()
  const body = { skill_id: source.skill, project_id: source.id }
  const summary = await send(page, form, 70, endpoint + '/publish', body, 201)
  assert(summary.id && summary.id !== source.skill)
  assert.equal(summary.name, name)
  assert.equal(summary.is_remote, false)
  assert.equal(summary.note_count, 1)
  await form.waitFor({ state: 'hidden' })
  await page.locator('.po-page').getByText(summary.id, { exact: true }).waitFor()
  published = await api(endpoint + '/' + summary.id)
  assert.equal(published.id, summary.id)
  assert.equal(published.source_project_id, source.id)
  assert.equal(published.source_project_name, source.name)
  for (const k of ['schema_version', 'skill', 'notes', 'decisions']) assert.deepEqual(published.package[k], data[k])
  await button(page, localLabel).click()
  const recent = dialog(page, localLabel)
  assert.equal(await field(recent, 'Registry ID').inputValue(), summary.id)
  await button(recent, 'Cancel').click()
  await recent.waitFor({ state: 'hidden' })
}

async function bring({ page, api }, status) {
  await list(page, target)
  await button(page, localLabel).click()
  const form = dialog(page, localLabel)
  const key = field(form, 'Registry ID')
  const into = field(form, 'Destination project')
  assert.equal(await key.inputValue(), '')
  await key.fill('wrong-id')
  await invalid(form, 'Enter a valid ID')
  await key.fill(published.id)
  assert.deepEqual(await preview(form), published.package)
  assert.equal(await into.inputValue(), '')
  assert.deepEqual(await into.locator('option').evaluateAll(options => options.map(o => o.value)), ['', target.id])
  await invalid(form, 'Project is required')
  const review = form.getByRole('checkbox')
  await review.check()
  await into.selectOption(target.id)
  await invalid(form, 'I have checked the full file')
  assert(!await review.isChecked())
  await review.check()
  if (status === 201) {
    // Switching to an unknown entry must discard the previous consent and scope.
    const missing = '00000000-0000-0000-0000-000000000001'
    const [notHere] = await Promise.all([
      page.waitForResponse(r => urlPath(r) === endpoint + '/' + missing), key.fill(missing)
    ])
    assert.equal(notHere.status(), 404)
    await review.waitFor({ state: 'detached' })
    assert.equal(await into.inputValue(), '')
    await key.fill(published.id)
    await review.waitFor()
    assert(!await review.isChecked())
    await into.selectOption(target.id)
    await review.check()
  }
  const body = { project_id: target.id, conflict_strategy: 'skip', local_only: true }
  const result = await send(page, form, 71, entry() + '/import', body, status)
  if (status === 409) {
    await form.getByRole('alert').filter({ hasText: 'The existing skill was kept.' }).waitFor()
    await button(form, 'Cancel').click()
  } else {
    assert(result.skill_id && result.skill_id !== source.skill)
    assert.equal(result.notes_created, 1)
    assert.equal(result.was_merged, false)
    target.skill = result.skill_id
    target.note = (await api(skill(target) + '/members')).notes[0].id
    assert(target.note && target.note !== source.note)
    await page.locator('.po-page li.po-row').getByText('Imported', { exact: true }).waitFor()
  }
  await form.waitFor({ state: 'hidden' })
}

async function verify({ page, api }, phase) {
  const record = await api(entry())
  assert.deepEqual(record, { ...published, import_count: target.skill ? 1 : 0 })
  for (const project of [source, target]) {
    const items = await api('/api/skills?project_id=' + project.id)
    assert.deepEqual(items.items.map(it => it.id), project.skill ? [project.skill] : [])
    assert.equal(items.total, items.items.length)
    if (project.skill) {
      const current = await api(skill(project))
      assert.equal(current.name, name)
      assert.equal(current.project_id, project.id)
      assert.equal(current.status, project === source ? 'active' : 'imported')
      const members = await api(skill(project) + '/members')
      assert.deepEqual(members.notes.map(n => n.id), [project.note])
      const note = await api('/api/notes/' + project.note)
      assert.equal(note.project_id, project.id)
      assert.equal(note.content, text)
    }
    await list(page, project)
  }
  reads.push({ phase, registry: published.id, version: record.package.schema_version,
    imports: record.import_count, source: source.skill, target: target.skill })
}

async function qualify(browser) {
  for (const phase of ['publish', 'import', 'reopen']) {
    if (phase !== 'publish') await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    const site = await session(browser)
    if (phase === 'publish') {
      await setup(site.api)
      await publish(site)
    } else if (phase === 'import') {
      await verify(site, 'before import')
      await bring(site, 201)
      await bring(site, 409)
    }
    await verify(site, phase)
    await site.context.close()
    assert.deepEqual(errors, [])
  }
  assert.deepEqual(requests, writes.map(w => w.method + ' ' + w.path))
  assert.deepEqual(writes.map(w => w.status), [201, 201, 409])
  console.log(JSON.stringify({ client: 'leptos', writes, reads, restarts: 2 }))
}

assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
assert(basename(env.TMPDIR).startsWith('po-ws-'))
require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
