/* Invoked only by tests/parite/upgrade.py on the reopened Obrain process.
 * No HTTP interceptions, injected session, test database or browser state. */
const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')
const { chromium } = require('playwright')
const { url, credentials, state, ordered } = JSON.parse(readFileSync(0, 'utf8'))
const base = new URL(url)
assert.equal(base.protocol, 'http:')
assert.equal(base.hostname, '127.0.0.1')
const workspace = '/workspace/upgrade'
const notes = workspace + '/notes'

async function verify(browser) {
  const page = await browser.newPage({ baseURL: base.href, locale: 'en-US' })
  const errors = [], wasm = [], visited = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('response', response => {
    const path = new URL(response.url()).pathname
    if (path.endsWith('.wasm') && response.ok()) wasm.push(path)
    if (path.startsWith('/assets/') && path.endsWith('.js')) errors.push('React bundle: ' + path)
    if (response.status() >= 500) errors.push(response.status() + ' ' + path)
  })
  const mode = await page.request.get('/next/po-mode.json')
  assert.equal((await mode.json()).leptos_only, true)

  async function legacy(path, target) {
    const response = await page.goto(path)
    assert.equal(response.status(), 200, path)
    const previous = response.request().redirectedFrom()
    assert(previous, 'expected old bookmark to redirect: ' + path)
    assert.equal(new URL(previous.url()).pathname, path)
    assert.equal(new URL(page.url()).pathname, target)
    visited.push(target)
  }
  async function title(value) {
    const heading = page.locator('h1').filter({ hasText: value }).last()
    await heading.waitFor()
    assert.equal((await heading.innerText()).trim(), value)
  }
  async function link(href, value) {
    const anchor = page.locator('a[href="' + href + '"]').filter({ hasText: value }).first()
    await anchor.waitFor()
    assert.equal((await anchor.innerText()).trim(), value)
  }

  await legacy('/', '/next/')
  await page.locator('input[type=email]').fill(credentials.email)
  await page.locator('input[type=password]').fill(credentials.password)
  await page.locator('form button[type=submit]').click()
  await link('/next' + workspace + '/overview', 'Upgrade')
  assert(wasm.some(path => path.startsWith('/next/')), 'missing Leptos WASM')

  await legacy(workspace, '/next' + workspace + '/overview')
  await title('Upgrade')
  await link('/next' + workspace + '/projects/fixture', 'Fixture')

  const plan = workspace + '/plans/' + state.plan
  const task = workspace + '/tasks/' + state.task
  await legacy(plan, '/next' + plan)
  await title('Passage')
  await page.getByText('Données antérieures', { exact: true }).first().waitFor()
  await link('/next' + task, 'Vérifier')

  await legacy(task, '/next' + task)
  await title('Vérifier')
  await page.getByText('Vérifier la reprise', { exact: true }).first().waitFor()
  await page.getByText('Relire', { exact: true }).first().waitFor()
  await link('/next' + workspace + '/decisions/' + state.decision, 'Conserver les UUID')

  await legacy(notes, '/next' + notes)
  const rows = page.locator('.po-rows > li .po-row-link[href^="/next' + notes + '/"]')
  await rows.nth(ordered.length - 1).waitFor({ state: 'attached' })
  const rendered = await rows.evaluateAll(links => links.map(a => ({
    id: new URL(a.href).pathname.split('/').pop(),
    title: a.textContent.trim(),
    text: a.closest('li').innerText
  })))
  assert.deepEqual(rendered.map(note => note.id), ordered, 'migrated note order')
  for (const { id, title, text } of rendered) {
    const [first, second] = state.notes[id].content.split('\n')
    assert.equal(title, first, id)
    if (second) assert(text.includes(second), id + ' preview')
  }
  for (const id of state.deleted) assert(!ordered.includes(id), 'resurrected ' + id)

  // An old bookmark, a mutation on the new engine and a fresh note from that engine.
  const changed = Object.values(state.notes).find(n => n.status === 'needs_review')
  for (const id of [state.search.orchiddepot, changed.id, state.search.orchidretour]) {
    const path = notes + '/' + id
    await legacy(path, '/next' + path)
    await title(state.notes[id].content)
  }
  assert.deepEqual(errors, [])
  console.log(JSON.stringify({ phase: 'leptos-reopen', browser: browser.version(), visited,
    ordered: rendered.map(note => note.id), deleted: state.deleted }))
}

async function main() {
  const executablePath = process.env.PO_CHROMIUM || undefined
  const browser = await chromium.launch({ headless: true, executablePath })
  try { await verify(browser) } finally { await browser.close() }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
