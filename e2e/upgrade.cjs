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
  // Compare a complete eight-layer response to what one can actually
  // traverse in Leptos, after the old server has been shut down.
  const project = workspace + '/projects/fixture/intelligence'
  const reading = suffix => page.waitForResponse(r =>
    new URL(r.url()).pathname === '/api/projects/fixture/' + suffix && r.request().method() === 'GET')
  const health = reading('intelligence/summary')
  await legacy(project, '/next'+project)
  assert((await health).ok())
  await title('Fixture')
  const pending = reading('graph')
  await legacy(project+'/graph','/next'+project+'/graph')
  const result = await pending
  assert(result.ok())
  assert.equal(new URL(result.url()).searchParams.get('layers').split(',').length,8)
  const { nodes,edges } = await result.json()
  const graph = page.locator('[data-nodes="'+nodes.length+'"][data-edges="'+edges.length+'"]')
  await graph.waitFor()
  const ids = nodes.map(n=>n.id)
  assert(ids.includes(state.task) && ids.includes(state.plan))
  const notesInGraph = nodes.filter(n=>n.type==='note').map(n=>n.id)
  assert.deepEqual(notesInGraph.sort(),Object.values(state.notes).filter(n=>n.status==='active').map(n=>n.id).sort())
  for(const id of state.deleted) assert(!ids.includes(id))
  const list = graph.locator('[data-graph-nodes] li[data-entity]')
  for(let n=50; n<nodes.length; n+=50) {
    await graph.getByRole('button',{name:'Load more',exact:true}).click()
    await list.nth(n).waitFor()
  }
  assert.deepEqual(await list.evaluateAll(all=>all.map(item=>item.dataset.entity)),ids)
  const neighbors = async id => {
    await graph.locator('[data-entity="'+id+'"] button').click()
    const focus = graph.locator('[data-focus="'+id+'"]')
    await focus.waitFor()
    const incident = edges.filter(e=>e.source===id || e.target===id)
    const actual = await focus.locator('li[data-from]').evaluateAll(items=>items.map(item=>
      [item.dataset.from,item.dataset.relation,item.dataset.to]))
    assert.deepEqual(actual, incident.map(e=>[e.source,e.type,e.target]))
    return incident
  }
  // An API response and its rendered projection can agree while both are
  // missing an edge. Compare them to the independent write manifest as well.
  const links = edges.filter(e=>e.type==='LINKED_TO').map(e=>[e.source,e.target])
  // A project is the scope of the drawing. Unlike task and plan nodes,
  // it need not be a vertex. The API oracle checks all project links too.
  const projected = id => state.anchors[id]
    .filter(a => a.entity_type !== 'project' || ids.includes(state.project))
    .map(a => a.entity_id)
  const expectedLinks = notesInGraph.flatMap(id=>projected(id).map(target=>[id,target]))
  assert.deepEqual(links.sort(),expectedLinks.sort())
  for (const id of Object.values(state.search)) {
    const incident = await neighbors(id)
    assert.deepEqual(incident.filter(e=>e.type==='LINKED_TO' && e.source===id)
      .map(e=>e.target).sort(),projected(id).sort())
  }
  const adjacent = await neighbors(state.plan)
  assert(adjacent.some(e=>[e.source,e.target].includes(state.task)))
  await neighbors(state.task)
  await link('/next'+task, nodes.find(n=>n.id===state.task).label)
  const projection = reading('embeddings/projection')
  await legacy(project+'/vector-space','/next'+project+'/vector-space')
  const scatter = await projection
  assert(scatter.ok())
  const {points} = await scatter.json()
  if (points.length) {
    const dots = page.locator('circle[data-point]')
    await dots.nth(points.length-1).waitFor()
    assert.deepEqual(await dots.evaluateAll(all=>all.map(p=>p.dataset.point)), points.map(p=>p.id))
  } else {
    await page.locator('.po-page .po-empty-title').filter({hasText:'No results'}).waitFor()
  }
  assert.deepEqual(errors, [])
  console.log(JSON.stringify({ phase: 'leptos-reopen', browser: browser.version(), visited,
    graph: { nodes:nodes.length, edges:edges.length, links:links.length, projection:points.length },
    ordered: rendered.map(note => note.id), deleted: state.deleted }))
}

async function main() {
  const executablePath = process.env.PO_CHROMIUM || undefined
  const browser = await chromium.launch({ headless: true, executablePath })
  try { await verify(browser) } finally { await browser.close() }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
