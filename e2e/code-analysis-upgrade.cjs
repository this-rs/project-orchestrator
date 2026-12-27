'use strict'
// python3 e2e/launch.py --leptos-only node e2e/code-analysis-upgrade.cjs
// The three explicit files exercise the real CALLS graph. No language model:
// launch.py disables embeddings, plans specify their entry point and the server
// uses heuristic community labels.
const assert = require('node:assert/strict')
const { readFileSync, statSync } = require('node:fs')
const { mkdir, writeFile } = require('node:fs/promises')
const { basename, join } = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const project = env.PO_TEST_PROJECT
const slug = 'ws-proof'
const detect = '/api/code/processes/detect'
const enrich = '/api/code/communities/enrich'
const plan = '/api/code/plan-implementation'
const processes = '/api/code/processes?project_slug=' + slug
const communities = '/api/code/communities?min_size=1&project_slug=' + slug
const plans = '/api/plans?workspace_slug=convergence'
const sourceFiles = ['src/run.rs', 'src/start.rs', 'src/lock.rs']
const symbols = ['run', 'start', 'until_free']
const source = [
  'use crate::start::start;\n\npub fn run() {\n    start();\n}\n',
  'use crate::lock::until_free;\n\npub fn start() {\n    until_free();\n}\n',
  'pub fn until_free() {}\n'
]
const wish = { project_slug: slug, description: 'Queue requests until the lock is free',
  entry_points: [sourceFiles[2]], scope: 'file', auto_create_plan: false }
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
  const root = join(env.TMPDIR, 'project')
  await mkdir(join(root, 'src'))
  for (const [i, file] of sourceFiles.entries()) {
    await writeFile(join(root, file), source[i], { flag: 'wx' })
  }
  const synced = await api('/api/projects/' + slug + '/sync?force=true', {})
  if (synced.status !== 'running') {
    assert.equal(synced.files_synced, sourceFiles.length)
    assert.equal(synced.errors, 0)
  }
  // Wait for the asynchronous structural analysis, without using the operation
  // under test to supply a missing result.
  const deadline = Date.now() + 90000
  while ((await api(communities)).total_files !== sourceFiles.length) {
    if (Date.now() >= deadline) assert.fail('structural analytics did not cover all three files')
    await delay(400)
  }
}

async function readProcess(api, expected) {
  const found = (await api(processes)).processes.filter(p => p.id === expected.id)
  assert.equal(found.length, 1)
  assert.equal(found[0].step_count, 3)
  const detail = await api('/api/code/processes/detail?process_id=' + encodeURIComponent(expected.id))
  for (const key of ['label', 'id', 'entry_point', 'terminal', 'process_type']) {
    assert.equal(detail[key], expected[key])
  }
  assert.deepEqual(detail.steps.map(s => s.function_id), expected.steps)
  assert.deepEqual(detail.steps.map(s => s.order), [1, 2, 3])
  assert.deepEqual(detail.steps.map(s => s.name), symbols)
  assert.deepEqual(detail.steps.map(s => basename(s.file_path)), sourceFiles.map(f => basename(f)))
}

async function readCommunities(api, expected) {
  const rows = await api(communities)
  assert.equal(rows.total_files, sourceFiles.length)
  assert.equal(rows.community_count, expected.length)
  for (const group of expected) {
    const row = rows.communities.find(c => c.id === group.id)
    assert(row)
    assert.equal(row.size, group.size)
    assert.equal(row.label, group.label)
    // Obrain returns the top three members. This graph has exactly three files.
    assert.deepEqual(row.key_files.map(f => basename(f)).sort(), group.members.map(f => basename(f)).sort())
  }
}

async function readPlan(api, expected) {
  const listing = await api(plans)
  assert.equal(listing.total, 1)
  assert.equal(listing.items[0].id, expected.plan_id)
  const whole = await api('/api/plans/' + expected.plan_id)
  assert.equal(whole.plan.id, expected.plan_id)
  assert.equal(whole.plan.title, expected.summary)
  assert(whole.plan.description.includes(wish.description))
  assert.equal(whole.tasks.length, expected.phases.length)
  assert(whole.tasks.length > 0)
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
    if (pathname.startsWith('/api/') && request.method() !== 'GET') writes.push(pathname)
    return route.continue()
  })
  await page.goto('/next/workspace/convergence/admin')
  const form = page.locator('dialog[open]')
  const field = name => form.getByLabel(name, { exact: true })
  const report = form.locator('[data-analysis-report]')
  const open = async task => {
    await page.locator('[data-code-analysis="' + slug + '"]').click()
    await field('Operation').selectOption(task)
  }
  const close = async () => {
    await button(form.locator('footer'), 'Close').click()
    await form.waitFor({ state: 'hidden' })
  }
  const run = async (path, expected, label = 'Run') => {
    const submit = button(form, label)
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url() === baseURL + path && r.request().method() === 'POST', { timeout: 120000 }),
      submit.click()
    ])
    assert.equal(response.status(), 200)
    assert.deepEqual(response.request().postDataJSON(), expected)
    const body = await response.json()
    await report.waitFor()
    assert.equal(await report.getByRole('alert').count(), 0, await report.innerText())
    assert(await submit.isDisabled())
    return body
  }
  const implementation = async create => {
    await open('plan')
    if (!create) {
      await button(form, 'Preview only').click()
      await form.getByRole('alert').waitFor()
    }
    await field('Description').fill(wish.description)
    await field('Files or symbols, one per line').fill(wish.entry_points[0])
    await field('Scope').selectOption(wish.scope)
    const persist = form.getByRole('checkbox', { name: 'Save a plan and its tasks' })
    assert(!await persist.isChecked())
    if (create) await persist.check()
    const calculated = await run(plan, { ...wish, auto_create_plan: create }, create ? 'Create plan' : 'Preview only')
    assert(calculated.phases.length > 0)
    assert(['low', 'medium', 'high'].includes(calculated.total_risk))
    const files = calculated.phases.flatMap(p => [...(p.modifications ?? []).map(m => m.file),
      ...(p.branches ?? []).flatMap(branch => branch.files)])
    assert(files.some(f => f.endsWith(sourceFiles[2])))
    assert((await report.innerText()).includes(calculated.summary))
    if (create) {
      assert.match(calculated.plan_id, /^[0-9a-f-]{36}$/)
      await report.locator('a[href$="/plans/' + calculated.plan_id + '"]').waitFor()
    } else {
      assert.equal(calculated.plan_id, undefined)
      assert.equal(await report.locator('a').count(), 0)
    }
    await close()
    return calculated
  }
  return { open, close, run, report, implementation }
}

async function qualify(browser) {
  const { context, api } = await session(browser)
  await seed(api)
  const { open, close, run, report, implementation } = await actions(context)
  await open('processes')
  const detected = await run(detect, { project_slug: slug })
  assert.equal(detected.total, 1)
  const flow = detected.processes[0]
  assert.equal(flow.step_count, 3)
  assert.equal(flow.entry_point, flow.steps[0])
  assert.equal(flow.terminal, flow.steps[2])
  await report.locator('summary').click()
  assert.deepEqual(await report.locator('li').allTextContents(), flow.steps)
  await close()
  await readProcess(api, flow)
  verified.push('run → start → until_free')

  const before = await api(communities)
  await open('communities')
  const enriched = await run(enrich, { project_slug: slug })
  assert.equal(enriched.total, enriched.communities.length)
  const files = enriched.communities.flatMap(c => c.members.map(path => basename(path))).sort()
  assert.deepEqual(files, sourceFiles.map(f => basename(f)).sort())
  assert.deepEqual(before.communities.flatMap(c => c.key_files.map(f => basename(f))).sort(), files)
  for (const [i, group] of enriched.communities.entries()) {
    assert.equal(group.enriched_by, 'heuristic')
    assert(group.label && group.cohesion >= 0 && group.cohesion <= 1)
    assert.equal(group.size, group.members.length)
    const details = report.locator('details').nth(i)
    assert((await details.locator('summary').innerText()).includes(group.label))
    await details.locator('summary').click()
    assert.deepEqual(await details.locator('li').allTextContents(), group.members)
  }
  await close()
  await readCommunities(api, enriched.communities)
  verified.push('heuristic labels, members and cohesion')

  assert.equal((await api(plans)).total, 0)
  await implementation(false)
  assert.equal((await api(plans)).total, 0)
  const saved = await implementation(true)
  await readPlan(api, saved)
  verified.push('preview has no durable plan, explicit creation includes all tasks')
  await context.close()

  await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const final = await session(browser)
  await readProcess(final.api, flow)
  await readCommunities(final.api, enriched.communities)
  await readPlan(final.api, saved)
  verified.push('all three read back after restart')
  await final.context.close()
  assert.deepEqual(errors, [])
  assert.deepEqual(writes, [detect, enrich, plan, plan])
  console.log(JSON.stringify({ client: 'leptos', verified, writes, restarts: 1 }))
}

isolated()
require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
