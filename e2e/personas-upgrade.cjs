'use strict'
// python3 e2e/launch.py --leptos-only node e2e/personas-upgrade.cjs
// All persona writes for #46–51 come from Leptos. Only the projects,
// indexed source and control relations are seeded through the API.
const assert = require('node:assert/strict')
const { mkdir, writeFile } = require('node:fs/promises')
const { join, basename } = require('node:path')
const { promisify } = require('node:util')
const restart = promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const endpoint = '/api/personas'
const route = '/workspace/persona-proof/personas/manage'
const symbol = 'persona_fixture_entry'
const file = 'fixture-reader.rs'
const noteText = 'Imported knowledge must be copied into the destination project.'
const label = { manual: 'Guide', pattern: 'Files only', entry: 'Functions only' }
const first = 'Initial review', revised = 'Revised review'
const urlPath = r => new URL(r.url()).pathname
const exact = name => ({ name, exact: true })
const field = (root, name) => root.getByLabel(name, { exact: true })
const button = (root, name) => root.getByRole('button', exact(name))
const dialog = (page, name) => page.getByRole('dialog', exact(name))
const row = (root, title) => root.locator('li.po-row').filter({ has: root.page().getByText(title, { exact: true }) })
const save = form => form.locator('button[type=submit]')
const at = id => endpoint + '/' + id
const ids = {}, writes = [], requests = [], reads = [], errors = []

function check(row, expected) {
  for (const [k, v] of Object.entries(expected)) assert.deepEqual(row[k], v, k)
}

async function setup(api) {
  const root = join(env.TMPDIR, 'persona-source')
  await mkdir(root)
  await writeFile(join(root, file), 'pub fn ' + symbol + '() -> u32 { 42 }\n', { flag: 'wx' })
  await writeFile(join(root, 'unrelated.rs'), 'pub fn unrelated() {}\n', { flag: 'wx' })
  ids.source = (await api('/api/projects', { name: 'Source', slug: 'persona-source', root_path: root })).id
  ids.target = (await api('/api/projects', { name: 'Target', slug: 'persona-target', profile: 'work' })).id
  assert(ids.source && ids.target && ids.source !== ids.target)
  await api('/api/workspaces', { name: 'Personas', slug: 'persona-proof' })
  for (const id of [ids.source, ids.target]) await api('/api/workspaces/persona-proof/projects', { project_id: id })
  const sync = await api('/api/projects/persona-source/sync?force=true', {})
  assert(!sync.skipped_reason)
  assert.notEqual(sync.status, 'running')
  assert(sync.files_synced >= 2 && sync.errors === 0)
}

async function session(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const auth = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(auth.ok())
  const headers = { Authorization: 'Bearer ' + (await auth.json()).token }
  const api = async (path, data, missing = false) => {
    const response = await context.request.fetch(path, { method: data ? 'POST' : 'GET', data, headers, maxRedirects: 0 })
    if (missing) return assert.equal(response.status(), 404, path)
    assert(response.ok(), path + ' gave ' + response.status())
    const body = await response.text()
    return body ? JSON.parse(body) : undefined
  }
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    if (r.resourceType() === 'script' && !urlPath(r).startsWith('/next/')) errors.push(urlPath(r))
    if (urlPath(r).startsWith(endpoint) && r.method() !== 'GET') requests.push(r.method() + ' ' + urlPath(r))
  })
  return { context, page, api }
}

async function scope(page, project) {
  await page.goto(route)
  assert.equal(urlPath(page), '/next' + route)
  await field(page.locator('.po-page'), 'Project').selectOption(project)
}

async function send(page, number, method, path, body, status, trigger) {
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method() === method && urlPath(r) === path), trigger.click()
  ])
  assert.equal(response.status(), status, method + ' ' + path)
  assert.deepEqual(response.request().postDataJSON(), body)
  writes.push({ number, method, path, status })
  return status === 204 ? undefined : response.json()
}

async function menu(page, item, name) {
  await item.locator('button.po-row-menu').click()
  await page.getByRole('menuitem', exact(name)).click()
}

async function editor(page, mode, project) {
  await button(page, 'New persona').click()
  const form = dialog(page, 'New persona')
  await field(form, 'Project').selectOption(project)
  await field(form, 'Build mode').selectOption(mode)
  return form
}

async function create(page, mode) {
  const form = await editor(page, mode, ids.source)
  const data = { project_id: ids.source, name: label[mode], description: first }
  await field(form, 'Name').fill(data.name)
  await field(form, 'Description').fill(first)
  if (mode === 'pattern') {
    data.file_pattern = '*fixture-reader.rs'
    await field(form, 'Glob pattern').fill(data.file_pattern)
  } else if (mode === 'entry') {
    data.entry_function = symbol
    data.depth = 2
    await field(form, 'Entry function').fill(symbol)
    await field(form, 'Traversal depth').fill(String(data.depth))
  }
  const manual = mode === 'manual'
  const reply = await send(page, manual ? 46 : 51, 'POST', manual ? endpoint : at('auto-build'), data, 201, save(form))
  check(reply, { name: data.name, project_id: ids.source, origin: manual ? 'manual' : 'auto_build' })
  assert(reply.id)
  ids[mode] = reply.id
  await form.waitFor({ state: 'hidden' })
  await row(page.locator('.po-page'), data.name).waitFor()
}

async function linkControls(api) {
  // Subgraphs carry canonical IDs. The UI must unlink that exact symbol,
  // leaving the very same file and function on a second persona intact.
  const pattern = await api(at(ids.pattern) + '/subgraph')
  const entry = await api(at(ids.entry) + '/subgraph')
  assert.equal(pattern.files.length, 1)
  assert.equal(entry.functions.length, 1)
  ids.file = pattern.files[0].entity_id
  ids.function = entry.functions[0].entity_id
  assert.equal(basename(ids.file), file)
  assert.equal(ids.function, ids.file + ':' + symbol + ':1')
  const root = at(ids.manual)
  await api(root + '/files', { file_path: ids.file })
  await api(root + '/functions', { function_name: symbol })
  ids.note = (await api('/api/notes', { project_id: ids.source, content: noteText, note_type: 'tip' })).id
  await api(root + '/notes/' + ids.note, { weight: 0.5 })
}

async function transfer({ page, api }, strategy, status) {
  const bundle = await api(at(ids.manual) + '/export')
  assert.equal(bundle.schema_version, 1)
  assert.equal(bundle.notes.length, 1)
  assert.equal(bundle.notes[0].content, noteText)
  await scope(page, ids.target)
  const form = await editor(page, 'import', ids.target)
  const source = field(form, 'Persona package (JSON)')
  if (!ids.copy) {
    const before = requests.length
    await source.fill('{}')
    await save(form).click()
    await form.getByRole('alert').filter({ hasText: 'Paste a persona package with a name.' }).waitFor()
    assert.equal(requests.length, before, 'invalid package produced a write')
  }
  await source.fill(JSON.stringify(bundle))
  if (strategy === 'replace') await form.getByRole('checkbox').check()
  const data = { project_id: ids.target, package: bundle, conflict_strategy: strategy }
  const reply = await send(page, 50, 'POST', at('import'), data, status, save(form))
  const id = reply.persona_id
  assert(id && id !== ids.manual)
  assert.equal(reply.notes_imported, status === 200 ? 0 : 1)
  await form.waitFor({ state: 'hidden' })
  const { notes } = await api(at(id) + '/subgraph')
  assert.equal(notes.length, 1)
  if (status === 200) {
    assert.equal(id, ids.copy)
    assert.equal(notes[0].entity_id, ids.copyNote)
  } else {
    assert.notEqual(id, ids.copy)
    ids.copy = id
    ids.copyNote = notes[0].entity_id
    assert.notEqual(ids.copyNote, ids.note)
  }
  await row(page.locator('.po-page'), label.manual).getByText(bundle.persona.description, { exact: true }).waitFor()
}

async function unlink({ page, api }, kind, key) {
  const id = ids[kind]
  const code = ids[key]
  await menu(page, row(page.locator('.po-page'), label[kind]), 'Files · Functions')
  const links = dialog(page, label[kind])
  const part = key + 's'
  const path = at(id) + '/' + part
  const body = key === 'file' ? { file_path: code } : { function_name: code }
  for (const cancel of [true, false]) {
    await menu(page, row(links, code), 'Unlink')
    const confirm = dialog(page, 'Unlink this element?')
    await confirm.getByText(code, { exact: true }).waitFor()
    if (cancel) await button(confirm, 'Cancel').click()
    else await send(page, key === 'file' ? 48 : 49, 'DELETE', path, body, 204, button(confirm, 'Unlink'))
    await confirm.waitFor({ state: 'hidden' })
    assert.deepEqual((await api(at(id) + '/subgraph'))[part].map(e => e.entity_id), cancel ? [code] : [])
  }
  await links.getByText('Nothing linked yet', { exact: true }).waitFor()
  await button(links.locator('footer'), 'Close').click()
  await links.waitFor({ state: 'hidden' })
}

async function change(site) {
  const { page, api } = site
  await scope(page, ids.source)
  await unlink(site, 'pattern', 'file')
  await unlink(site, 'entry', 'function')
  await menu(page, row(page.locator('.po-page'), label.manual), 'Edit')
  const edit = dialog(page, 'Edit persona')
  const description = field(edit, 'Description')
  assert.equal(await description.inputValue(), first)
  await description.fill(revised)
  await send(page, 47, 'PUT', at(ids.manual), { description: revised }, 200, save(edit))
  await edit.waitFor({ state: 'hidden' })
  const old = ids.copy
  await transfer(site, 'replace', 201)
  ids.replaced = old
  await api(at(old), undefined, true)
}

async function verify({ page, api }, edited) {
  const description = edited ? revised : first
  const source = [ids.manual, ids.pattern, ids.entry]
  for (const [project, expected] of [[ids.source, source], [ids.target, [ids.copy]]]) {
    const list = await api(endpoint + '?project_id=' + project)
    assert.equal(list.total, expected.length)
    assert.deepEqual(list.items.map(p => p.id).sort(), [...expected].sort())
    await scope(page, project)
    for (const id of expected) {
      const mode = id === ids.pattern ? 'pattern' : id === ids.entry ? 'entry' : 'manual'
      const name = label[mode]
      const text = mode === 'manual' ? description : first
      const origin = id === ids.copy ? 'imported' : id === ids.manual ? 'manual' : 'auto_build'
      check(await api(at(id)), { id, name, project_id: project, description: text, origin })
      await row(page.locator('.po-page'), name).getByText(text, { exact: true }).waitFor()
      const graph = await api(at(id) + '/subgraph')
      const linked = (part, yes, code) => assert.deepEqual(graph[part].map(e => [e.entity_id, e.weight]), yes ? [[code, 1]] : [])
      linked('files', id === ids.manual || (id === ids.pattern && !edited), ids.file)
      linked('functions', id === ids.manual || (id === ids.entry && !edited), ids.function)
      if (mode === 'manual') {
        assert.equal(graph.notes.length, 1)
        assert.equal(graph.notes[0].weight, 0.5)
        const note = graph.notes[0].entity_id
        assert.equal(note, id === ids.manual ? ids.note : ids.copyNote)
        check(await api('/api/notes/' + note), { id: note, content: noteText, project_id: project })
      }
    }
    assert.equal(await page.locator('.po-page li.po-row').count(), expected.length)
  }
  if (edited) await api(at(ids.replaced), undefined, true)
  reads.push({ source, destination: ids.copy, copiedNote: ids.copyNote, edited })
}

async function qualify(browser) {
  for (const phase of ['create', 'edit', 'reopen']) {
    if (phase !== 'create') await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    const site = await session(browser)
    if (phase === 'create') {
      await setup(site.api)
      await scope(site.page, ids.source)
      for (const mode of ['manual', 'pattern', 'entry']) await create(site.page, mode)
      assert.equal(new Set([ids.manual, ids.pattern, ids.entry]).size, 3)
      await linkControls(site.api)
      await transfer(site, 'skip', 201)
      await verify(site, false)
    } else if (phase === 'edit') {
      await verify(site, false)
      await transfer(site, 'skip', 200)
      await change(site)
      await verify(site, true)
    } else await verify(site, true)
    await site.context.close()
    assert.deepEqual(errors, [])
  }
  assert.deepEqual(requests, writes.map(w => w.method + ' ' + w.path))
  assert.deepEqual(writes.map(w => w.number), [46, 51, 51, 50, 50, 48, 49, 47, 50])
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
