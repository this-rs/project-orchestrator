'use strict'
// PO_TEST_SEMANTIC=1 PO_TEST_DELAY_EMBEDDINGS=1 python3 e2e/launch.py --leptos-only node e2e/backfill-upgrade.cjs
// #3–4. These commands apply to the entire database. Only the disposable
// launcher may run them, against the deterministic loopback vector fixture.
const assert = require('node:assert/strict')
const { readFileSync, statSync } = require('node:fs')
const { basename, join } = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const execute = require('node:util').promisify(require('node:child_process').execFile)
const { chromium } = require('playwright')
const { env } = process
const baseURL = env.PO_TEST_URL
const project = env.PO_TEST_PROJECT
const admin = '/next/workspace/convergence/admin'
const jobs = '/api/admin/backfill-'
const notes = '/api/notes'
const plain = 'amber harbor lantern compass voyage lighthouse restless seabird atlas winter sunrise'
const texts = [plain, plain + ' quiet']
const kinds = ['embeddings', 'synapses']
const requests = [], writes = [], reads = [], errors = []
const button = (root, name) => root.getByRole('button', { name, exact: true })
const pathOf = r => new URL(r.url()).pathname

function isolated() {
  for (const key of ['PO_ISOLATED_OBRAIN', 'PO_LEPTOS_ONLY', 'PO_TEST_SEMANTIC', 'PO_TEST_DELAY_EMBEDDINGS'])
    assert.equal(env[key], '1', key)
  assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
  assert.match(project, /^[0-9a-f-]{36}$/)
  assert(basename(env.TMPDIR).startsWith('po-ws-'))
  assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
  assert(readFileSync(env.PO_TEST_RESTART).equals(readFileSync(join(__dirname, 'launch.py'))))
  for (const file of ['po-obrain-base', 'substrate.meta'])
    assert(statSync(join(env.TMPDIR, 'base', file)).isFile())
}

async function session(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  const api = async (path, data) => {
    const method = data ? 'POST' : 'GET'
    const response = await context.request.fetch(path, { method, headers, data, maxRedirects: 0 })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    return response.json()
  }
  const source = await api('/api/projects/ws-proof')
  assert.equal(source.id, project)
  assert.equal(source.root_path, join(env.TMPDIR, 'project'))
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    const url = new URL(r.url())
    if (url.origin !== baseURL || (r.resourceType() === 'script' && !url.pathname.startsWith('/next/')))
      errors.push('unexpected origin or script')
    if (url.pathname.startsWith('/api/admin/') && r.method() !== 'GET')
      requests.push(r.method() + ' ' + url.pathname)
  })
  return { context, page, api }
}

async function start({ page, api }, kind) {
  const path = jobs + kind, status = path + '/status'
  const panel = page.locator('[data-backfill="' + kind + '"]')
  await panel.getByText('idle', { exact: true }).waitFor()
  await button(panel, 'Start').click()
  const form = page.locator('dialog[open]')
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method() === 'POST' && pathOf(r) === path),
    button(form, 'Start').click()
  ])
  assert.equal(response.status(), 202)
  assert.deepEqual(response.request().postDataJSON(), {})
  const accepted = await response.json()
  assert.equal(accepted.status, 'running')
  assert(accepted.started_at && !accepted.finished_at)
  await form.waitFor({ state: 'hidden' })

  const deadline = Date.now() + 60000
  let job = await api(status)
  while (job.status === 'running' && Date.now() < deadline) {
    await delay(250)
    job = await api(status)
  }
  assert.equal(job.started_at, accepted.started_at)
  assert.equal(job.status, 'completed', kind + ' ended with ' + job.status)
  assert(job.finished_at && !job.error)
  const { total, processed, errors, skipped, synapses_created } = job.progress
  assert.deepEqual({ total, processed, errors, skipped }, { total: 2, processed: 2, errors: 0, skipped: 0 })
  // This counts directed writes, including the reciprocal upsert. Check the
  // distinct pair and its weight independently in the persisted graph.
  if (kind === 'synapses') assert(synapses_created >= 2)
  // The POST schedules a status read and a poll while the job is running.
  // Let those settle so a stale in-flight response cannot stand in for Refresh.
  await panel.getByText('completed', { exact: true }).waitFor()
  const [refresh] = await Promise.all([
    page.waitForResponse(r => r.request().method() === 'GET' && pathOf(r) === status),
    button(panel, 'Refresh').click()
  ])
  assert(refresh.ok())
  assert.deepEqual(await refresh.json(), job)
  await panel.getByText('completed', { exact: true }).waitFor()
  await panel.locator('.po-row-facts').filter({ hasText: '2/2 · 0 Errors' }).waitFor()
  await button(panel, 'Start').waitFor()
  writes.push({ number: kind === 'embeddings' ? 3 : 4, path, status: response.status(), progress: job.progress })
}

async function inspect(api, fixture, query, phase, vectors, linked) {
  const ids = fixture.map(n => n.id)
  for (const [i, id] of ids.entries()) {
    const current = await api(notes + '/' + id)
    assert.equal(current.project_id, project)
    assert.equal(current.id, id)
    assert.equal(current.content, texts[i])
    assert.equal(current.status, 'active')
  }
  // The fake vector service alone understands this spelling. The workspace
  // scope excludes unscoped lexical hits, and the threshold separates the
  // exact match from its similar neighbour.
  const search = min => api(notes + '/search-semantic?' + new URLSearchParams({
    query, workspace_slug: 'convergence', limit: '20', min_similarity: String(min)
  }))
  const hits = await search(0.75)
  assert.deepEqual(hits.map(h => h.note.id), vectors ? ids : [], phase)
  if (vectors) {
    assert(hits[0].score > 0.9999)
    assert(hits[1].score > 0.95 && hits[1].score < 0.99)
    assert.deepEqual((await search(0.99)).map(h => h.note.id), [ids[0]])
  }
  const graph = await api('/api/projects/ws-proof/graph?layers=neural')
  const links = graph.edges.filter(e => e.type === 'SYNAPSE')
  assert.equal(links.length, linked ? 1 : 0, phase)
  const weight = links[0]?.attributes.weight
  if (linked) {
    assert.deepEqual([links[0].source, links[0].target], ids.slice().sort())
    assert(Math.abs(weight - hits[1].score) < 1e-5, phase + ' graph disagrees with semantic search')
  }
  const state = { ids, scores: hits.map(hit => hit.score), weight }
  reads.push({ phase, ...state })
  return state
}

async function qualify(browser) {
  const encoded = await execute('python3', ['-B', '-c',
    'from vecteurs_d_essai import chiffrer; import sys; print(chiffrer(sys.argv[1]))', plain],
    { cwd: join(__dirname, '..', 'tests', 'parite') })
  const query = encoded.stdout.trim()
  assert(query.startsWith('≈') && !texts.some(t => t.includes(query)))
  let fixture, saved
  for (const phase of ['seed', 'compute', 'reopen']) {
    if (phase !== 'seed') await execute(env.PO_TEST_RESTART, [], { timeout: 190000 })
    const site = await session(browser)
    const { api, page } = site
    for (const kind of kinds) assert.deepEqual(await api(jobs + kind + '/status'), { status: 'idle' })
    if (phase === 'seed') {
      assert.equal((await api(notes + '?snapshot=true&offset=0&limit=1')).total, 0)
      fixture = []
      for (const content of texts)
        fixture.push(await api(notes, { project_id: project, note_type: 'tip', content }))
      assert.notEqual(fixture[0].id, fixture[1].id)
      await inspect(api, fixture, query, 'no embeddings', false, false)
    } else if (phase === 'compute') {
      await inspect(api, fixture, query, 'provider enabled', false, false)
      await page.goto(admin)
      assert.equal(pathOf(page), admin)
      await start(site, 'embeddings')
      await inspect(api, fixture, query, 'embeddings only', true, false)
      await start(site, 'synapses')
      saved = await inspect(api, fixture, query, 'connected', true, true)
    } else {
      // Job metadata is process-local. Search results and graph edges are not.
      assert.deepEqual(await inspect(api, fixture, query, 'reopened', true, true), saved)
    }
    await site.context.close()
    assert.deepEqual(errors, [])
  }
  assert.deepEqual(requests, kinds.map(kind => 'POST ' + jobs + kind))
  console.log(JSON.stringify({ client: 'leptos', writes, reads, restarts: 2 }))
}

isolated()
chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
