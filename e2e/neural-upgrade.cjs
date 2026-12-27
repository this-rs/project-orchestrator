'use strict'
// python3 e2e/launch.py --leptos-only node e2e/neural-upgrade.cjs
// Admin #9–11 and notes #43–45 share these three commands. The global ones
// must never be driven on a user-supplied server or a reused database.
const assert = require('node:assert/strict')
const { execFile } = require('node:child_process')
const { readFileSync, statSync } = require('node:fs')
const { writeFile } = require('node:fs/promises')
const { basename, join } = require('node:path')
const restart = require('node:util').promisify(execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const project = env.PO_TEST_PROJECT
const path = '/workspace/neural/notes'
const notes = '/api/notes'
const energy = notes + '/update-energy'
const reinforce = notes + '/neurons/reinforce'
const decay = notes + '/neurons/decay'
const controls = new Map([
  [energy, { ids: [9, 45], name: 'Update energy scores' }],
  [reinforce, { ids: [10, 43], name: 'Reinforce Neurons' }],
  [decay, { ids: [11, 44], name: 'Decay synapses' }]
])
const button = (root, name) => root.getByRole('button', { name, exact: true })
const pathname = r => new URL(r.url()).pathname
const writes = [], reads = [], requests = [], errors = []

function isolated() {
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  assert.notEqual(env.PO_TEST_SEMANTIC, '1', 'this test starts with no vector-generated edges')
  assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
  assert.match(project, /^[0-9a-f-]{36}$/)
  assert(basename(env.TMPDIR).startsWith('po-ws-'))
  assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
  assert(readFileSync(env.PO_TEST_RESTART).equals(readFileSync(join(__dirname, 'launch.py'))))
  for (const file of ['po-obrain-base', 'substrate.meta']) {
    assert(statSync(join(env.TMPDIR, 'base', file)).isFile())
  }
}

async function session(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  const api = async (url, data, method = data ? 'POST' : 'GET') => {
    const response = await context.request.fetch(url, { method, headers, data, maxRedirects: 0 })
    assert(response.ok(), method + ' ' + url + ' gave ' + response.status())
    const body = await response.text()
    return body ? JSON.parse(body) : undefined
  }
  const source = await api('/api/projects/ws-proof')
  assert.equal(source.id, project)
  assert.equal(source.root_path, join(env.TMPDIR, 'project'))
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    if (r.resourceType() === 'script' && !pathname(r).startsWith('/next/')) errors.push(pathname(r))
    if (pathname(r).startsWith(notes) && r.method() !== 'GET') requests.push(r.method() + ' ' + pathname(r))
  })
  return { context, page, api }
}

async function seed(api) {
  // A project which has never synced is dormant and exempt from decay.
  await writeFile(join(env.TMPDIR, 'project', 'neural.rs'), 'pub fn neural_fixture() {}\n', { flag: 'wx' })
  const synced = await api('/api/projects/ws-proof/sync?force=true', {})
  assert(synced.files_synced >= 1 && synced.errors === 0)
  assert((await api('/api/projects/ws-proof')).last_synced)
  const other = (await api('/api/projects', { slug: 'control', name: 'Control', profile: 'work' })).id
  assert(other && other !== project)
  await api('/api/workspaces', { slug: 'neural', name: 'Neural' })
  for (const id of [project, other]) await api('/api/workspaces/neural/projects', { project_id: id })
  const add = (project_id, content) => api(notes, { project_id, note_type: 'tip', content,
    anchors: [{ entity_type: 'project', entity_id: project_id }] })
  const a = await add(project, 'Neural alpha'), b = await add(project, 'Neural beta')
  const control = await add(other, 'Separate project')
  assert.equal(new Set([a.id, b.id, control.id]).size, 3)
  // REST creation always starts at 1.0. Only fixture setup supplies a signed
  // delta. Seed 0.04, below Obrain's 0.05 floor, and a reciprocal 0.5 pair.
  const seeded = await api(reinforce, { note_ids: [a.id, b.id], energy_boost: -0.96 })
  assert.equal(seeded.synapses_reinforced, 2)
  return [a, b, control]
}

async function check(api, fixture, phase, score, weight, archived = false) {
  for (const [index, original] of fixture.entries()) {
    const row = await api(notes + '/' + original.id)
    for (const key of ['id', 'project_id', 'content']) assert.equal(row[key], original[key], phase + ' ' + key)
    assert.equal(row.status, index === 1 && archived ? 'archived' : 'active')
    assert(Math.abs(row.energy - (index === 2 ? 1 : score)) < 1e-12, phase + ' energy ' + row.energy)
  }
  // The graph projects only the smaller UUID → larger UUID. The two decay
  // pass counts below independently check that both directions existed.
  const graph = await api('/api/projects/ws-proof/graph?layers=neural')
  const links = graph.edges.filter(e => e.type === 'SYNAPSE')
  assert.equal(links.length, weight === null ? 0 : 1, phase)
  if (weight !== null) {
    assert.deepEqual([links[0].source, links[0].target], [fixture[0].id, fixture[1].id].sort())
    assert(Math.abs(links[0].attributes.weight - weight) < 1e-12, phase + ' weight')
  }
  reads.push({ phase, energy: score, weight, archived })
}

async function open(page) {
  await page.goto(path)
  await page.getByText('Note maintenance', { exact: true }).click()
  assert.equal(pathname(page), '/next' + path)
  await page.locator('.po-shell .po-line--open').waitFor()
}

async function post(page, command, payload, expected, message, submit) {
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method() === 'POST' && pathname(r) === command),
    submit.click()
  ])
  assert.equal(response.status(), 200, command)
  assert.equal(response.url(), baseURL + command)
  assert.deepEqual(response.request().postDataJSON(), payload)
  const result = await response.json()
  assert.deepEqual(result, expected)
  await page.locator('.vw-toast:has(.po-tone--success)').getByText(message, { exact: true }).waitFor()
  writes.push({ forms: controls.get(command).ids, command, payload, result })
}

async function globalAction(page, command, expected, message) {
  const { name } = controls.get(command)
  const dialog = page.getByRole('dialog', { name, exact: true })
  const trigger = button(page.locator('.po-group'), name)
  const count = requests.length
  await trigger.click()
  await dialog.getByText('These actions affect all projects, regardless of the current selection.',
    { exact: true }).waitFor()
  await button(dialog, 'Cancel').click()
  await dialog.waitFor({ state: 'hidden' })
  assert.equal(requests.length, count)
  await trigger.click()
  await post(page, command, {}, expected, message, button(dialog, name))
  await dialog.waitFor({ state: 'hidden' })
}

async function strengthen(page, fixture) {
  const flag = note => page.getByRole('checkbox', { name: 'Select ' + note.content, exact: true })
  const run = button(page, controls.get(reinforce).name)
  const [a, b, other] = fixture
  const allowed = new Set([a.id, b.id])
  const links = page.locator('a.po-row-link[href^="/next' + path + '/"]')
  for (const note of fixture) await flag(note).waitFor()
  const order = (await links.evaluateAll(rows => rows.map(a => a.pathname.split('/').pop())))
    .filter(id => allowed.has(id))
  assert.equal(order.length, 2)
  const ordered = order.map(id => fixture.find(n => n.id === id))
  // Cross-project selection stays inert. Click in reverse order to make
  // sure the payload uses rendered order, not the order of the clicks.
  assert(await run.isDisabled())
  await flag(ordered[1]).click()
  assert(await run.isDisabled())
  await flag(other).click()
  assert(await run.isDisabled())
  await flag(other).click()
  await flag(ordered[0]).click()
  await post(page, reinforce, { note_ids: order }, {
    neurons_boosted: 2, synapses_reinforced: 2, notes_wired: 2, energy_boost: 0.2, synapse_boost: 0.05
  }, '2 boosted, 2 synapses', run)
}

async function qualify(browser) {
  let fixture
  for (const phase of ['seed', 'archive', 'revive', 'reopen']) {
    if (phase !== 'seed') await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    const { api, page, context } = await session(browser)
    if (phase === 'seed') {
      fixture = await seed(api)
      await check(api, fixture, 'seed', 0.04, 0.5)
      await open(page)
      await globalAction(page, energy, { notes_updated: 2, half_life_days: 90 },
        'Updated energy for 2 notes (half-life: 90d)')
      await check(api, fixture, 'floor', 0, 0.5)
      await strengthen(page, fixture)
      await check(api, fixture, 'boost', 0.2, 0.55)
    } else if (phase === 'archive') {
      await check(api, fixture, 'persisted boost', 0.2, 0.55)
      await api(notes + '/' + fixture[1].id, { status: 'archived' }, 'PATCH')
      await check(api, fixture, 'inactive endpoint', 0.2, 0.55, true)
      await open(page)
      // The 5% archive cap rounds up to one directed edge per pass.
      for (const n of [2, 1]) await globalAction(page, decay, {
        synapses_decayed: n, synapses_pruned: 1, decay_amount: 0.01, prune_threshold: 0.1
      }, 'Weakened ' + n + ' synapses and archived 1.')
      await check(api, fixture, 'decay', 0.2, null, true)
    } else if (phase === 'revive') {
      await check(api, fixture, 'persisted decay', 0.2, null, true)
      await api(notes + '/' + fixture[1].id, { status: 'active' }, 'PATCH')
      await open(page)
      await strengthen(page, fixture)
      // Revival restores the archived weight. A newly created pair would be 0.5.
      await check(api, fixture, 'revived', 0.4, 0.55)
    } else await check(api, fixture, 'persisted revival', 0.4, 0.55)
    await context.close()
    assert.deepEqual(errors, [])
  }
  assert.deepEqual(requests, writes.map(w => 'POST ' + w.command))
  assert.deepEqual(writes.map(w => w.command), [energy, reinforce, decay, decay, reinforce])
  console.log(JSON.stringify({ client: 'leptos', writes, reads, restarts: 3 }))
}

isolated()
require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
