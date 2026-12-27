'use strict'
// python3 e2e/launch.py --leptos-only node e2e/upkeep-upgrade.cjs
// No provider, decisions, chat sessions or credentials. launch.py disables
// embeddings. Bootstrap must surface its failed step even though HTTP is 200.
const assert = require('node:assert/strict')
const { readFileSync, statSync } = require('node:fs')
const { mkdir, writeFile } = require('node:fs/promises')
const { basename, join } = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const project = env.PO_TEST_PROJECT
const scores = '/api/admin/update-fabric-scores'
const bootstrap = '/api/admin/bootstrap-knowledge-fabric'
const skills = '/api/admin/skill-maintenance'
const button = (root, name) => root.getByRole('button', { name, exact: true })
const writes = [], errors = [], verified = []

function isolated() {
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  assert.notEqual(env.PO_TEST_SEMANTIC, '1')
  assert.notEqual(env.PO_TEST_CHAT, '1')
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
  const api = async (path, data) => {
    const method = data ? 'POST' : 'GET'
    const response = await context.request.fetch(path, { headers, data, method, maxRedirects: 0, timeout: 60000 })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    const body = await response.text()
    return body && JSON.parse(body)
  }
  const source = await api('/api/projects/ws-proof')
  assert.equal(source.id, project)
  assert.equal(source.root_path, join(env.TMPDIR, 'project'))
  return { context, api }
}

async function seed(api) {
  const directory = join(env.TMPDIR, 'control')
  await mkdir(directory)
  const other = await api('/api/projects', { name: 'Control', slug: 'control', root_path: directory })
  assert(other.id && other.id !== project)
  for (const [slug, folder, files] of [['control', directory, ['control']],
    ['ws-proof', join(env.TMPDIR, 'project'), ['alpha', 'beta', 'gamma']]]) {
    for (const file of files) {
      await writeFile(join(folder, file + '.rs'), 'pub fn ' + file + '() -> bool { true }\n', { flag: 'wx' })
    }
    const synced = await api('/api/projects/' + slug + '/sync?force=true', {})
    if (synced.status === 'running') {
      const until = Date.now() + 60000
      while (!(await api('/api/projects/' + slug)).last_synced && Date.now() < until) await delay(300)
      assert((await api('/api/projects/' + slug)).last_synced)
    } else {
      assert.equal(synced.files_synced, files.length)
      assert.equal(synced.errors, 0)
    }
  }
  return other.id
}

const risk = (api, slug) => api('/api/code/risk-assessment?project_slug=' + slug)
async function graph(api, control, expected) {
  assert.deepEqual(await risk(api, 'control'), control, 'other project changed')
  const rows = (await risk(api, 'ws-proof')).risk_files.sort((a, b) => a.path.localeCompare(b.path))
  assert.deepEqual(rows.map(r => basename(r.path)), ['alpha.rs', 'beta.rs', 'gamma.rs'])
  assert.deepEqual(rows.map(r => r.factors.knowledge_gap), expected)
  for (const { risk_score, factors: f } of rows) {
    const score = 0.3 * f.pagerank + 0.3 * f.churn + 0.25 * f.knowledge_gap + 0.15 * f.betweenness
    assert(Math.abs(score - risk_score) < 1e-10)
  }
  return rows
}

const reports = async (api, id) => (await api('/api/notes?project_id=' + id + '&tags=maintenance-report')).items
async function verifyReport(api, other, tracking) {
  const notes = await reports(api, project)
  assert.equal(notes.length, 1)
  assert.equal(notes[0].project_id, project)
  assert(notes[0].tags.includes('level:hourly'))
  const note = await api('/api/notes/' + notes[0].id)
  assert.deepEqual(JSON.parse(note.content), tracking)
  assert.deepEqual(await reports(api, other), [])
}

async function actions(context) {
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
    if (pathname.startsWith('/api/admin/') && request.method() !== 'GET') writes.push(pathname)
    return route.continue()
  })
  await page.goto('/next/workspace/convergence/admin')
  const open = page.locator('[data-upkeep="' + project + '"]')
  const form = page.locator('dialog[open]')
  const field = name => form.getByLabel(name, { exact: true })
  const close = async () => {
    await button(form.locator('footer'), 'Close').click()
    await form.waitFor({ state: 'hidden' })
  }
  const run = async (path, expected) => {
    const submit = button(form, 'Run')
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url() === baseURL + path && r.request().method() === 'POST', { timeout: 120000 }),
      submit.click()
    ])
    assert.equal(response.status(), 200)
    assert.deepEqual(response.request().postDataJSON(), expected)
    const result = await response.json()
    await form.locator('[data-upkeep-report]').waitFor({ state: 'attached' })
    assert(await submit.isDisabled(), 'no double submission from the report')
    return result
  }
  await open.click()
  await form.getByText('Project · Ws Proof', { exact: true }).waitFor()
  await field('Operation').selectOption('skills')
  await field('Maintenance level').selectOption('daily')
  await form.getByText(/note energy across all projects/).waitFor()
  await button(form, 'Cancel').click()
  assert.deepEqual(writes, [])
  return { open, form, field, close, run }
}

async function qualify(browser) {
  const initial = await session(browser)
  const other = await seed(initial.api)
  await initial.context.close()
  // First sync can trigger its own asynchronous bootstrap. Start a fresh
  // process before introducing the controlled links measured below.
  await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const { api, context } = await session(browser)
  const control = await risk(api, 'control')
  assert.equal(control.total_files, 1)
  const anchor = entity_id => ({ entity_type: 'file', entity_id })
  const note = await api('/api/notes', { project_id: project, note_type: 'observation',
    content: 'Documented for the graph score check', anchors: [anchor('alpha.rs')] })
  await graph(api, control, [1, 1, 1])
  const { open, form, field, close, run } = await actions(context)
  await open.click()
  assert.equal(await field('Operation').inputValue(), 'scores')
  const scored = await run(scores, { project_id: project })
  assert.equal(scored.fabric_scores_computed, true)
  assert.equal(scored.risk_scores_computed, 3)
  assert.equal(scored.knowledge_density_computed, 3)
  await form.getByText('Risk scores · 3', { exact: true }).waitFor()
  await close()
  await graph(api, control, [0, 1, 1])
  verified.push('one documented file')

  await api('/api/notes/' + note.id + '/links', anchor('beta.rs'))
  await graph(api, control, [0, 1, 1])
  await open.click()
  await field('Operation').selectOption('bootstrap')
  await form.getByText(/decisions and discussions across all projects/).waitFor()
  const result = await run(bootstrap, { project_id: project })
  assert(result.steps_completed.some(step => step.step === 'update_fabric_scores' && step.risk_scores_computed === 3))
  assert(result.steps_failed.some(step => step.step === 'backfill_decision_embeddings'))
  for (const step of result.steps_failed) {
    await form.getByRole('alert').filter({ hasText: step.step }).waitFor()
  }
  await close()
  const frozen = await graph(api, control, [0, 0, 1])
  verified.push('two documented files, partial bootstrap reported')

  assert.deepEqual(await reports(api, project), [])
  await open.click()
  await field('Operation').selectOption('skills')
  await field('Maintenance level').selectOption('hourly')
  const kept = await run(skills, { project_id: project, level: 'hourly' })
  assert.equal(kept.level, 'hourly')
  assert.deepEqual(kept.warnings, [])
  const { tracking } = kept
  assert.equal(tracking.maintenance_level, 'hourly')
  const metrics = ['health_score', 'active_synapses', 'mean_energy', 'skill_count', 'note_count']
  for (const metric of metrics) {
    const delta = tracking.after[metric] - tracking.before[metric]
    assert(Math.abs(tracking['delta_' + metric] - delta) < 1e-10, metric)
  }
  assert.equal(tracking.success_rate, metrics.filter(m => tracking['delta_' + m] >= (m === 'mean_energy' ? -0.01 : 0)).length / metrics.length)
  await form.getByText('Notes · ' + tracking.before.note_count + ' → ' + tracking.after.note_count,
    { exact: true }).waitFor()
  await close()
  await verifyReport(api, other, tracking)
  verified.push('hourly metrics and stored report')
  await context.close()

  await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const final = await session(browser)
  await verifyReport(final.api, other, tracking)
  assert.deepEqual(await graph(final.api, control, [0, 0, 1]), frozen)
  verified.push('scores and report after restart')
  await final.context.close()
  assert.deepEqual(writes, [scores, bootstrap, skills])
  assert.deepEqual(errors, [])
  console.log(JSON.stringify({ client: 'leptos', verified, writes, restarts: 2 }))
}

isolated()
require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
