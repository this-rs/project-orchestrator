// Run only against the fresh native store owned by e2e/launch.py.
// The browser writes through Leptos. A separate REST read checks the committed values.
const assert = require('node:assert/strict')
const { mkdir, writeFile } = require('node:fs/promises')
const { join, dirname } = require('node:path')
const { promisify } = require('node:util')
const exec = promisify(require('node:child_process').execFile)
const { chromium } = require('playwright')

const env = process.env
const baseURL = env.PO_TEST_URL
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(new URL(baseURL).hostname, '127.0.0.1')
assert.equal(dirname(env.PO_TEST_RESTART), env.TMPDIR)
const root = '/next/workspace/catalog-proof'
const graphs = 'feature-graphs'
const own = ['skills', 'personas', 'protocols']
const visible = { timeout: 30000 }
const evidence = []
const errors = []

async function signIn(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  await page.goto('/next/')
  await page.locator('input[type=email]').fill(env.PO_TEST_EMAIL)
  await page.locator('input[type=password]').fill(env.PO_TEST_PASSWORD)
  const login = page.waitForResponse(r => r.url().endsWith('/auth/login'))
  await page.locator('button[type=submit]').click()
  const auth = await login
  assert(auth.ok(), 'password login failed')
  const headers = { Authorization: 'Bearer ' + (await auth.json()).token }
  await page.locator('a[href="/next/workspace/convergence/overview"]').waitFor(visible)
  async function request(method, path, data) {
    const response = await context.request.fetch(path, { method, headers, data, timeout: 65000 })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    const body = await response.text()
    return body ? JSON.parse(body) : undefined
  }
  return { page, context, request }
}

async function setup(request) {
  const post = (path, data) => request('POST', '/api/' + path, data)
  const source = join(env.TMPDIR, 'catalog-source')
  await mkdir(source)
  await mkdir(join(source, 'src'))
  await writeFile(join(source, 'src/lib.rs'), 'pub fn catalog_fixture() -> usize { 42 }\n', { flag: 'wx' })
  const software = await post('projects', {
    name: 'Catalog software', slug: 'catalog-software', root_path: source, profile: 'software',
  })
  const work = await post('projects', { name: 'Catalog work', slug: 'catalog-work', profile: 'work' })
  const workspace = await post('workspaces', { name: 'Catalog proof', slug: 'catalog-proof' })
  for (const project of [software, work]) {
    await post('workspaces/' + workspace.slug + '/projects', { project_id: project.id })
  }
  const indexed = await post('projects/' + software.slug + '/sync?force=true', {})
  assert(!indexed.skipped_reason, indexed.skipped_reason)
  assert.notEqual(indexed.status, 'running', 'expected a one-file project to finish indexing')
  const global = await post('personas', { name: 'Shared persona', model_preference: 'fixture' })
  const foreign = await post('skills', { name: 'Other workspace', project_id: env.PO_TEST_PROJECT })
  const scoped = await post('skills', { name: 'Only in work', project_id: work.id })
  const elsewhere = await post(graphs, { name: 'Other graph', project_id: env.PO_TEST_PROJECT })
  return { software, work, global, foreign, scoped, elsewhere }
}

async function writeThroughForm(page, method, path) {
  const form = page.locator('dialog[open]')
  const response = page.waitForResponse(r => new URL(r.url()).pathname === path && r.request().method() === method)
  await form.locator('button[type=submit]').click()
  const sent = await response
  assert(sent.ok(), method + ' ' + path + ' gave ' + sent.status())
  await form.waitFor({ state: 'hidden' })
  return { sent: sent.request().postDataJSON(), answer: await sent.json() }
}

const row = (page, kind, id) => page.locator('.po-row-link[href="' + root + '/' + kind + '/' + id + '"]')
const title = (page, name) => page.getByRole('heading', { name, exact: true, level: 1 }).waitFor(visible)
const projectSelect = page => page.locator('.po-page .po-filters-panel select').first()
const openForm = page => page.locator('.po-page-head button.vw-bouton--primaire').click()

// A skill, a persona or a protocol: written for the project that one looks at, then changed from the menu of its page.
async function knowledge(client, kind, fixture) {
  const { page, request } = client
  const { software, work } = fixture
  const list = '/api/' + kind
  await page.goto(root + '/' + kind + '?project=' + software.id)
  const projects = page.locator('.po-filters-panel select').first()
  await projects.locator('option[value="' + work.id + '"]').waitFor({ state: 'attached' })
  assert.equal(await projects.inputValue(), software.id)
  await page.locator('.po-page-head button.vw-bouton--primaire').click()
  const form = page.locator('dialog[open]')
  const chosen = form.locator('select').filter({ has: page.locator('option[value="' + software.id + '"]') })
  assert.equal(await chosen.inputValue(), software.id)
  const name = 'Catalog ' + kind
  await form.locator('input').first().fill(name)
  await form.locator('textarea').first().fill('Cold start proof')
  if (kind === 'protocols') await form.locator('textarea').nth(1).fill('prepare\ncheck\n\nship')
  const result = await writeThroughForm(page, 'POST', list)
  assert.equal(result.sent.project_id, software.id)
  assert.equal(result.answer.project_id, software.id)
  const id = result.answer.id
  assert(id)
  await page.goto(root + '/' + kind + '?project=' + software.id)
  const link = row(page, kind, id)
  await link.waitFor(visible)
  assert.equal(await link.innerText(), name)
  await link.click()
  await title(page, name)
  await page.locator('.po-thing').getByText(software.name, { exact: true }).waitFor(visible)
  const path = list + '/' + id
  const finalName = name + ' revised'
  await page.locator('.po-thing-does button[aria-haspopup=menu]').click()
  await page.getByRole('menuitem', { name: 'Edit', exact: true }).click()
  assert.equal(await form.locator('input').first().inputValue(), name)
  await form.locator('input').first().fill(finalName)
  await form.locator('textarea').first().fill('Saved from Leptos')
  const edit = await writeThroughForm(page, 'PUT', path)
  assert.deepEqual(edit.sent, { name: finalName, description: 'Saved from Leptos' }, 'only what changed is sent')
  await title(page, finalName)
  const saved = await request('GET', path)
  assert.equal(saved.project_id, software.id)
  assert.equal(saved.name, finalName)
  assert.equal(saved.description, 'Saved from Leptos')
  evidence.push({ kind, id, name: finalName, project_id: software.id })
  return { kind, id, name: finalName, path, saved }
}

// One runs a protocol from its page, and follows the run there while something else makes it go on.
async function followed({ page, request }, protocol) {
  const { states, transitions, entry_state, terminal_states } = protocol.saved
  assert.deepEqual(states.map(it => it.name).sort(), ['check', 'prepare', 'ship'])
  assert.equal(transitions.length, 2)
  assert(transitions.some(it => it.from_state === entry_state && it.trigger === 'next'))
  assert(transitions.some(it => it.to_state === terminal_states[0]))
  await page.goto(root + '/protocols/' + protocol.id)
  await page.locator('.po-machine .po-figure img').waitFor(visible)
  await page.locator('.po-thing-does .vw-bouton--primaire').click()
  await page.waitForURL(url => url.searchParams.has('run'))
  const run = new URL(page.url()).searchParams.get('run')
  const followed = page.locator('.po-run')
  const steps = followed.locator('.po-row-title .po-row-words')
  await steps.first().waitFor(visible)
  assert.deepEqual(await steps.allInnerTexts(), ['prepare'])
  await request('POST', '/api/protocols/runs/' + run + '/transition', { trigger: 'next' })
  await steps.nth(1).waitFor(visible)
  assert.deepEqual(await steps.allInnerTexts(), ['prepare', 'check'])
  await followed.locator('button[aria-haspopup=menu]').click()
  await page.getByRole('menuitem', { name: 'Cancel run', exact: true }).click()
  await page.getByRole('alertdialog').or(page.locator('dialog[open]')).getByRole('button', { name: 'Cancel run', exact: true }).click()
  await followed.getByText('Cancelled', { exact: true }).waitFor(visible)
  assert.equal((await request('GET', '/api/protocols/runs/' + run)).status, 'cancelled')
  await page.goto(root + '/protocols?view=runs')
  const link = page.locator('.po-row-link[href="' + root + '/protocols/' + protocol.id + '?run=' + run + '"]')
  await link.waitFor(visible)
  assert.equal(await link.innerText(), protocol.name)
  await link.click()
  await followed.getByText('Cancelled', { exact: true }).waitFor(visible)
  evidence.push({ test: 'a protocol run, followed live and stopped from its page', run })
}

async function graph(client, fixture) {
  const { page, request } = client
  const { software, work } = fixture
  const list = '/api/' + graphs
  await page.goto(root + '/' + graphs + '?project=' + software.id)
  const projects = projectSelect(page)
  await projects.locator('option[value="' + software.id + '"]').waitFor({ state: 'attached' })
  assert.equal(await projects.inputValue(), software.id)
  await openForm(page)
  const form = page.locator('dialog[open]')
  const chosen = form.locator('select').first()
  assert.equal(await chosen.inputValue(), software.id)
  assert.equal(await chosen.locator('option[value="' + work.id + '"]').count(), 0, 'work has no code')
  const name = 'Catalog ' + graphs
  await form.locator('input').first().fill(name)
  await form.locator('textarea').fill('Cold start proof')
  const result = await writeThroughForm(page, 'POST', list)
  assert.equal(result.sent.project_id, software.id)
  assert.equal(result.answer.project_id, software.id)
  const id = result.answer.id
  assert(id)
  await title(page, name)
  await page.goto(root + '/' + graphs + '?project=' + software.id)
  const link = row(page, graphs, id)
  await link.waitFor(visible)
  assert.equal(await link.innerText(), name)
  await link.click()
  await title(page, name)
  await page.locator('.po-thing').getByText(software.name, { exact: true }).waitFor(visible)
  const path = list + '/' + id
  await page.locator('.po-thing-does button').first().click()
  await form.locator('select').first().selectOption('function')
  await form.locator('input').fill('catalog_fixture')
  const add = await writeThroughForm(page, 'POST', path + '/entities')
  assert.deepEqual(add.sent, { entity_type: 'function', entity_id: 'catalog_fixture' })
  await page.locator('.po-row-title').getByText('Catalog fixture', { exact: true }).waitFor(visible)
  // What it is made of can be gone round.
  await page.locator('.po-tour canvas, .po-tour img, .po-tour svg').first().waitFor(visible)
  const saved = await request('GET', path)
  assert.equal(saved.project_id, software.id)
  assert.equal(saved.name, name)
  assert.equal(saved.description, 'Cold start proof')
  assert.equal(saved.entities.length, 1)
  assert.equal(saved.entities[0].entity_type.toLowerCase(), 'function')
  evidence.push({ kind: graphs, id, name, project_id: software.id })
  return { kind: graphs, id, name, path, saved }
}

async function scopesAndPages(client, fixture, skill) {
  const { page, request } = client
  const { software, work, foreign, scoped, global, elsewhere } = fixture
  // One of no project is of the workspace, and not of a project that one looks at.
  await page.goto(root + '/personas?project=' + work.id)
  await page.locator('.po-empty').waitFor(visible)
  assert.equal(await row(page, 'personas', global.id).count(), 0)
  await page.goto(root + '/personas')
  await row(page, 'personas', global.id).click()
  await title(page, global.name)
  await page.locator('.po-facts').getByText('fixture', { exact: true }).waitFor(visible)
  // Nor is one of another workspace in a list of this one.
  await page.goto(root + '/' + graphs)
  await page.locator('.po-page .po-row-link').first().waitFor(visible)
  assert.equal(await row(page, graphs, elsewhere.id).count(), 0)
  // Leave the list while seeding, so no subscription can amplify the REST traffic.
  await page.goto('about:blank')
  for (let i = 0; i < 100; i++) {
    await request('POST', '/api/skills', { project_id: software.id, name: 'Page fixture ' + i })
  }
  const offsets = new Set()
  page.on('request', req => {
    const url = new URL(req.url())
    if (url.pathname === '/api/skills' && url.searchParams.get('project_id') === software.id) {
      offsets.add(url.searchParams.get('offset'))
    }
  })
  await page.goto(root + '/skills?project=' + work.id)
  await row(page, 'skills', scoped.id).waitFor(visible)
  assert.equal(await row(page, 'skills', skill.id).count(), 0)
  await page.locator('.po-filters-line button[aria-controls]').click()
  await page.locator('.po-filters-panel select').first().selectOption(software.id)
  await row(page, 'skills', scoped.id).waitFor({ state: 'detached' })
  // A page comes when one is near the end of the one before.
  const rows = page.locator('.po-page .po-row-link')
  for (const shown of [50, 100, 101]) {
    await page.waitForFunction(n => document.querySelectorAll('.po-page .po-row-link').length >= n, shown)
    await rows.last().scrollIntoViewIfNeeded()
  }
  await row(page, 'skills', skill.id).waitFor(visible)
  assert.equal(await row(page, 'skills', foreign.id).count(), 0)
  assert(offsets.has('0') && offsets.has('100'), 'expected the second REST page')
  const ids = await rows.evaluateAll(nodes => nodes.map(n => n.getAttribute('href').split('/').pop()))
  assert.equal(new Set(ids).size, ids.length)
  assert(ids.length >= 101)
  await page.locator('input[type=search]').fill('Saved from LEPTOS')
  await page.waitForURL(url => url.searchParams.get('q') === 'Saved from LEPTOS')
  await page.waitForFunction(() => document.querySelectorAll('.po-page .po-row-link').length === 1)
  assert.equal(await rows.innerText(), skill.name)
  evidence.push({ test: 'project changes, global, foreign, pagination and search', total: ids.length, offsets: [...offsets] })
}

// Stall just the workspace binding. The destination must not offer to write
// into the preceding workspace while its own projects are still unknown.
async function switchWorkspace({ page }, fixture, graph) {
  await page.goto(root + '/' + graphs + '?project=' + fixture.software.id)
  await row(page, graphs, graph.id).waitFor(visible)
  const origin = await page.evaluate(() => performance.timeOrigin)
  const target = '/next/workspace/convergence'
  const projects = '**/api/workspaces/convergence/projects'
  let resume
  const gate = new Promise(resolve => { resume = resolve })
  await page.route(projects, async route => {
    await gate
    await route.continue()
  })
  const pending = page.waitForRequest(projects)
  try {
    await page.locator('.po-workspace-choice').click()
    await page.getByRole('menuitem', { name: 'Convergence', exact: true }).click()
    await pending
    const link = page.locator('a[href="' + target + '/' + graphs + '"]')
    await link.waitFor({ state: 'attached' })
    if (!await link.isVisible()) {
      await page.locator('section').filter({ has: link }).locator('button.po-nav-title').click()
    }
    await link.click()
    await page.waitForURL(url => url.pathname === target + '/' + graphs)
    await projectSelect(page).waitFor({ state: 'attached' })
    assert.equal(await page.evaluate(() => performance.timeOrigin), origin, 'expected SPA navigation')
    assert.equal(await projectSelect(page).locator('option[value="' + fixture.software.id + '"]').count(), 0)
    assert.equal(await row(page, graphs, graph.id).count(), 0)
    await openForm(page)
    const form = page.locator('dialog[open]')
    assert.equal(await form.locator('select option').count(), 0, 'no project of the one before is offered')
    await form.locator('input').first().fill('Nowhere')
    await form.locator('button[type=submit]').click()
    await form.locator('.vw-champ-erreur').waitFor(visible)
    await page.keyboard.press('Escape')
    await form.waitFor({ state: 'hidden' })
  } finally {
    resume()
  }
  await page.locator('.po-row-link[href="' + target + '/' + graphs + '/' + fixture.elsewhere.id + '"]').waitFor(visible)
  await page.unroute(projects)
  await openForm(page)
  const offered = page.locator('dialog[open] select').first().locator('option')
  await offered.filter({ hasText: 'Ws Proof' }).waitFor({ state: 'attached' })
  assert.deepEqual(await offered.allInnerTexts(), ['Ws Proof'])
  evidence.push({ test: 'in-place workspace switch with delayed project response' })
}

async function qualify(browser) {
  const client = await signIn(browser)
  const fixture = await setup(client.request)
  const written = []
  for (const kind of own) written.push(await knowledge(client, kind, fixture))
  await followed(client, written.find(it => it.kind === 'protocols'))
  written.push(await graph(client, fixture))
  await scopesAndPages(client, fixture, written[0])
  await switchWorkspace(client, fixture, written.find(it => it.kind === graphs))
  await client.context.close()
  await exec(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const after = await signIn(browser)
  for (const { kind, id, name, path, saved } of written) {
    const restored = await after.request('GET', path)
    for (const key of ['id', 'project_id', 'name', 'description']) assert.equal(restored[key], saved[key])
    await after.page.goto(root + '/' + kind + '?project=' + fixture.software.id)
    await row(after.page, kind, id).click()
    await title(after.page, name)
    if (kind === 'protocols') {
      assert.deepEqual(restored.transitions, saved.transitions)
      await after.page.getByText('prepare → check', { exact: true }).waitFor(visible)
    }
    if (kind === graphs) {
      assert.equal(restored.entities[0].entity_id, saved.entities[0].entity_id)
      await after.page.locator('.po-row-title').getByText('Catalog fixture', { exact: true }).waitFor(visible)
    }
  }
  await after.context.close()
  assert.deepEqual(errors, [])
  evidence.push({ test: 'native Obrain restart and fresh login', screens: written.length })
  console.log(JSON.stringify(evidence))
}

;(async () => {
  const browser = await chromium.launch({ headless: true })
  try { await qualify(browser) } finally { await browser.close() }
})().catch(err => { console.error(err); process.exitCode = 1 })
