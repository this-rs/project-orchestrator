'use strict'
// python3 e2e/launch.py --leptos-only node e2e/features-upgrade.cjs
// #32. Only workspace membership and indexed source come from the API.
// All auto-build attempts go through the Leptos editor.
const assert = require('node:assert/strict')
const { mkdir, writeFile } = require('node:fs/promises')
const { join, basename } = require('node:path')
const { promisify } = require('node:util')
const restart = promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const endpoint = '/api/feature-graphs'
const build = endpoint + '/auto-build'
const route = '/workspace/feature-proof/feature-graphs/manage'
const writes = [], requests = [], reads = [], errors = []
const left = { slug: 'source', symbol: 'persona_fixture_entry', depth: 3, imports: true }
const right = { slug: 'target', symbol: 'other_fixture_entry', depth: 1, imports: false }
const urlPath = r => new URL(r.url()).pathname
const exact = name => ({ name, exact: true })
const field = (root, name) => root.getByLabel(name, { exact: true })
const button = (root, name) => root.getByRole('button', exact(name))
const dialog = (page, name) => page.getByRole('dialog', exact(name))
const row = (root, title) => root.locator('li.po-row').filter({ has: root.page().getByText(title, { exact: true }) })

async function setup(api) {
  await api('/api/workspaces', { name: 'Features', slug: 'feature-proof' })
  for (const project of [left, right]) {
    const slug = 'feature-' + project.slug
    const root = join(env.TMPDIR, slug)
    await mkdir(root)
    project.file = join(root, 'fixture-reader.rs')
    await writeFile(project.file, 'pub fn ' + project.symbol + '() -> u32 { 42 }\n', { flag: 'wx' })
    project.id = (await api('/api/projects', { name: slug, slug, root_path: root })).id
    assert(project.id)
    await api('/api/workspaces/feature-proof/projects', { project_id: project.id })
    const sync = await api('/api/projects/' + slug + '/sync?force=true', {})
    assert(!sync.skipped_reason)
    assert.notEqual(sync.status, 'running')
    assert(sync.files_synced === 1 && sync.errors === 0)
  }
  assert.notEqual(left.id, right.id)
}

async function session(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const auth = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(auth.ok())
  const headers = { Authorization: 'Bearer ' + (await auth.json()).token }
  const api = async (path, data) => {
    const response = await context.request.fetch(path, { method: data ? 'POST' : 'GET', data, headers, maxRedirects: 0 })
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

function payload(project) {
  return {
    project_id: project.id, name: 'Read ' + project.slug, description: 'Read from ' + project.slug,
    entry_function: project.symbol, depth: project.depth,
    include_relations: project.imports ? ['CALLS', 'IMPORTS'] : ['CALLS'], filter_community: false
  }
}

function checkHeader(project, graph) {
  const { depth, ...fields } = payload(project)
  const expected = { ...fields, id: project.graph, build_depth: depth, entity_count: 2 }
  for (const [k, v] of Object.entries(expected)) assert.deepEqual(graph[k], v, k)
}

function checkDetail(project, graph) {
  checkHeader(project, graph)
  // Obrain follows the source file's CONTAINS edge when walking from a
  // function. Neither fixture has any calls or imports between symbols.
  const actual = graph.entities.map(e => [e.entity_type.toLowerCase(), e.entity_id, e.role, e.file_path])
  assert.deepEqual(actual.sort(), [
    ['file', project.file, 'support', project.file],
    ['function', project.symbol, 'entry_point', project.file]
  ])
  assert.deepEqual(graph.relations, [])
}

async function listed(api, project) {
  const list = await api(endpoint + '?project_id=' + project.id)
  assert.equal(list.count, project.graph ? 1 : 0)
  assert.equal(list.feature_graphs.length, list.count)
  if (project.graph) checkHeader(project, list.feature_graphs[0])
}

async function contents(page, project) {
  const detail = dialog(page, payload(project).name)
  await row(detail, project.file).getByText('File · Helper', { exact: true }).waitFor()
  await row(detail, project.symbol).getByText('Function · Entry point', { exact: true }).waitFor()
  assert.equal(await detail.locator('li.po-row').count(), 2)
  await button(detail.locator('footer'), 'Close').click()
  await detail.waitFor({ state: 'hidden' })
}

async function create({ page, api }, project) {
  const body = payload(project)
  await scope(page, project.id)
  await page.locator('.po-page').getByText('No feature graphs yet', { exact: true }).waitFor()
  await button(page, 'Auto-build').click()
  const form = dialog(page, 'Auto-build feature graph')
  await field(form, 'Project').selectOption(project.id)
  await field(form, 'Name').fill(body.name)
  await field(form, 'Description').fill(body.description)
  await field(form, 'Depth').selectOption(String(project.depth))
  await field(form, 'Imports').setChecked(project.imports)
  await field(form, 'Filter by community').uncheck()
  const submit = button(form, 'Build')
  const entry = field(form, 'Entry Function')
  const send = async (symbol, status) => {
    await entry.fill(symbol)
    const [response] = await Promise.all([
      page.waitForResponse(r => r.request().method() === 'POST' && urlPath(r) === build), submit.click()
    ])
    assert.equal(response.status(), status)
    assert.deepEqual(response.request().postDataJSON(), { ...body, entry_function: symbol })
    writes.push({ number: 32, method: 'POST', path: build, status, symbol, project: project.id })
    return response
  }
  if (project === left) {
    await submit.click()
    await form.getByRole('alert').filter({ hasText: 'Entry function is required' }).waitFor()
    assert.equal(requests.length, 0)
    // The other project owns this symbol. A failed build must not leave a graph.
    await send(right.symbol, 404)
    await form.getByRole('alert').filter({ hasNotText: 'Entry function is required' }).waitFor()
    for (const source of [left, right]) await listed(api, source)
  }
  const graph = await (await send(project.symbol, 200)).json()
  assert(graph.id)
  project.graph = graph.id
  checkDetail(project, graph)
  await form.waitFor({ state: 'hidden' })
  await contents(page, project)
}

async function verify({ page, api }, phase) {
  for (const project of [left, right]) {
    await listed(api, project)
    if (!project.graph) continue
    const path = endpoint + '/' + project.graph
    checkDetail(project, await api(path))
    const stats = await api(path + '/statistics')
    assert.equal(stats.id, project.graph)
    assert.equal(stats.entity_count, 2)
    assert.deepEqual(stats.entity_breakdown, { File: 1, Function: 1 })
    assert.deepEqual(stats.role_breakdown, { support: 1, entry_point: 1 })
    await scope(page, project.id)
    const main = page.locator('.po-page')
    await row(main, payload(project).name).locator('button.po-row-menu').click()
    assert.equal(await main.locator('li.po-row').count(), 1)
    await page.getByRole('menuitem', exact('Entities')).click()
    await contents(page, project)
    reads.push({ phase, graph: project.graph, project: project.id, symbol: project.symbol, roles: stats.role_breakdown })
  }
}

async function qualify(browser) {
  for (const phase of ['initial', 'reopen', 'final']) {
    if (phase !== 'initial') await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    const site = await session(browser)
    if (phase === 'initial') {
      await setup(site.api)
      await create(site, left)
    } else if (phase === 'reopen') {
      await verify(site, 'before second build')
      await create(site, right)
      assert.notEqual(left.graph, right.graph)
    }
    await verify(site, phase)
    await site.context.close()
    assert.deepEqual(errors, [])
  }
  assert.deepEqual(requests, writes.map(w => w.method + ' ' + w.path))
  assert.deepEqual(writes.map(w => w.status), [404, 200, 200])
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
