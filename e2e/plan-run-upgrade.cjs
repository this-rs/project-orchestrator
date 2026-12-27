'use strict'
// W076. One actual browser submission on a new Obrain base. The only task is
// already done, so the runner skips the entire wave before dispatching agents.
const assert = require('node:assert/strict')
const { readFileSync, realpathSync, readdirSync, statSync } = require('node:fs')
const { basename, join } = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const execute = require('node:util').promisify(require('node:child_process').execFile)
const { env } = process
const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/
const title = 'W076 finished wave'
const slug = 'ws-proof'
const plans = '/api/plans/'
const pathOf = r => new URL(r.url()).pathname

function isolated() {
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  assert.notEqual(env.PO_TEST_CHAT, '1')
  assert.notEqual(env.PO_TEST_SEMANTIC, '1')
  assert.match(env.PO_TEST_URL, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
  assert.match(env.PO_TEST_PROJECT, uuid)
  assert(basename(env.TMPDIR).startsWith('po-ws-'))
  assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
  assert(readFileSync(env.PO_TEST_RESTART).equals(readFileSync(join(__dirname, 'launch.py'))))
  for (const file of ['po-obrain-base', 'substrate.meta']) {
    assert(statSync(join(env.TMPDIR, 'base', file)).isFile())
  }
  const cwd = join(env.TMPDIR, 'project')
  assert.equal(realpathSync(cwd), cwd)
  assert.deepEqual(readdirSync(cwd), [])
  return { cwd, project: env.PO_TEST_PROJECT }
}

async function prepare(api, ids) {
  // A branch may be created even if every task is complete. Use an empty,
  // temporary checkout with no templates, user configuration, commits or remote.
  await execute('git', ['init', '--quiet', '--template=', '--initial-branch=main'], {
    cwd: ids.cwd,
    env: { PATH: env.PATH, HOME: join(env.TMPDIR, 'home'), GIT_CONFIG_NOSYSTEM: '1' }
  })
  const plan = await api('/api/plans', 'POST', { project_id: ids.project, title, description: 'Isolated fixture' })
  assert.match(plan.id, uuid)
  ids.plan = plan.id
  const task = await api(plans + ids.plan + '/tasks', 'POST', {
    title: 'Already completed', description: 'No work left'
  })
  assert.match(task.id, uuid)
  ids.task = task.id
  assert.equal(new Set([ids.plan, ids.task, ids.project]).size, 3)
  await api('/api/tasks/' + ids.task, 'PATCH', { status: 'completed' })
  await api(plans + ids.plan, 'PATCH', { status: 'approved' })
}

async function checkPlan(get, ids, status) {
  const at = plans + ids.plan
  const project = await get('/api/projects/' + slug)
  assert.equal(project.id, ids.project)
  assert.equal(project.root_path, ids.cwd)
  const { plan, tasks } = await get(at)
  assert.deepEqual([plan.id, plan.project_id, plan.status, plan.title], [ids.plan, ids.project, status, title])
  assert.deepEqual(tasks.map(t => [t.task.id, t.task.status, t.depends_on]), [[ids.task, 'completed', []]])
  const place = await get('/api/tasks/' + ids.task + '/plan')
  assert.deepEqual([place.task_id, place.plan_id, place.project.id], [ids.task, ids.plan, ids.project])
  assert.deepEqual((await get(at + '/project')).map(p => [p.id, p.slug]), [[ids.project, slug]])
  const { waves, summary } = await get(at + '/waves')
  assert.deepEqual([summary.total_waves, summary.total_tasks, waves.length], [1, 1, 1])
  assert.deepEqual(waves[0].tasks.map(t => [t.id, t.status, t.depends_on, t.affected_files]),
    [[ids.task, 'completed', [], []]])
}

function checkWrite(ids, attempt) {
  assert.deepEqual(attempt, {
    method: 'POST', path: plans + ids.plan + '/run', phase: 'confirmed',
    body: {
      cwd: ids.cwd, project_slug: slug, triggered_by: 'manual', max_cost_usd: 2.5, max_tokens: 44,
      expected_plan: {
        primary_project_id: ids.project, multi_project: false,
        tasks: [{ task_id: ids.task, project_id: ids.project, status: 'completed', depends_on: [] }]
      }
    }
  })
}

function checkStart(ids, writes, status, result) {
  assert.equal(writes.length, 1)
  checkWrite(ids, writes[0])
  assert.equal(status, 202)
  assert.match(result.run_id, uuid)
  assert.notEqual(result.run_id, '00000000-0000-0000-0000-000000000000')
  assert(![ids.plan, ids.task, ids.project].includes(result.run_id))
  assert.deepEqual(result, { run_id: result.run_id, plan_id: ids.plan, total_waves: 1, total_tasks: 1 })
  return result.run_id
}

async function readBack(get, ids, previous) {
  await checkPlan(get, ids, 'completed')
  const path = '/api/runs/' + ids.run
  const saved = await get(path)
  assert.deepEqual(await get(plans + ids.plan + '/runs'), [saved])
  assert.deepEqual(await get(path + '/agent-executions'), [])
  assert.deepEqual([saved.run_id, saved.plan_id, saved.project_id], [ids.run, ids.plan, ids.project])
  assert.deepEqual([saved.status, saved.triggered_by, saved.cwd], ['completed', 'manual', ids.cwd])
  assert.deepEqual([saved.total_tasks, saved.completed_tasks, saved.failed_tasks], [1, [ids.task], []])
  assert.deepEqual([saved.active_agents, saved.tokens_used, saved.cost_usd], [[], 0, 0])
  assert.deepEqual(saved.limits, { budget: { max_cost_usd: 2.5, max_tokens: null }, session_max_tokens: 44 })
  assert(Date.parse(saved.completed_at) >= Date.parse(saved.started_at))
  if (previous) assert.deepEqual(saved, previous)
  return saved
}

function checkVisible(row, run) {
  assert.equal(row.id, run)
  assert.match(row.text, /\bcompleted\b/i)
  assert.match(row.text, /\b1\s*\/\s*1\b/)
  const numbers = value => (value.match(/[-+]?\d+(?:[.,]\d+)?/g) || []).map(x => Number(x.replace(',', '.')))
  assert.deepEqual(numbers(row.usd), [2.5])
  assert.deepEqual(numbers(row.tokens), [44])
}

async function session(browser, ids) {
  const context = await browser.newContext({ baseURL: env.PO_TEST_URL, locale: 'en-US' })
  const auth = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(auth.ok())
  const headers = { Authorization: 'Bearer ' + (await auth.json()).token }
  const api = async (path, method = 'GET', data) => {
    const response = await context.request.fetch(path, { method, data, headers, maxRedirects: 0, timeout: 60000 })
    assert.equal(response.status(), method === 'PATCH' ? 204 : 200, method + ' ' + path + ' gave ' + response.status())
    if (method !== 'PATCH') return response.json()
  }
  const project = await api('/api/projects/' + slug)
  assert.deepEqual([project.id, project.root_path], [ids.project, ids.cwd])
  return { context, api }
}

async function submit(page, api, ids, guard) {
  const open = page.locator('button[data-plan-start]')
  const dialog = page.locator('dialog[open]')
  const submit = dialog.locator('button[type=submit]')
  const path = plans + ids.plan + '/run'
  const edit = async (usd, tokens) => {
    await open.click()
    await dialog.locator('[data-run-usd] input').fill(usd)
    await dialog.locator('[data-run-tokens] input').fill(tokens)
  }
  for (const [phase, usd, tokens] of [
    ['cancel', '2.5', '44'], ['invalid-usd', '0', '44'], ['invalid-tokens', '2.5', '0']
  ]) {
    guard.phase = phase
    await edit(usd, tokens)
    if (phase !== 'cancel') {
      await submit.click()
      await dialog.getByRole('alert').first().waitFor()
    }
    await dialog.getByRole('button', { name: 'Cancel', exact: true }).click()
    await dialog.waitFor({ state: 'hidden' })
    assert.deepEqual(guard.writes, [])
    assert.deepEqual(await api(plans + ids.plan + '/runs'), [])
  }
  await edit('2.5', '44')
  await checkPlan(api, ids, 'approved')
  assert.deepEqual(guard.writes, [])
  guard.phase = 'confirmed'
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method() === 'POST' && pathOf(r) === path),
    submit.click()
  ])
  guard.phase = 'read'
  ids.run = checkStart(ids, guard.writes, response.status(), await response.json())
  await dialog.waitFor({ state: 'hidden' })
  const deadline = Date.now() + 30000
  while (true) {
    const saved = await api('/api/runs/' + ids.run)
    assert.deepEqual(saved.active_agents, [])
    if (saved.status === 'completed' && (await api(plans + ids.plan)).plan.status === 'completed') break
    assert(['running', 'completed'].includes(saved.status) && Date.now() < deadline, 'run did not complete')
    await delay(150)
  }
}

async function qualify(browser, ids) {
  const guard = { writes: [], errors: [], phase: 'navigation' }
  const readings = []
  let previous
  for (const phase of ['start', 'reopen']) {
    if (phase === 'reopen') await execute(env.PO_TEST_RESTART, [], { timeout: 190000 })
    const { context, api } = await session(browser, ids)
    try {
      if (phase === 'start') {
        await prepare(api, ids)
        await checkPlan(api, ids, 'approved')
        assert.deepEqual(await api(plans + ids.plan + '/runs'), [])
      }
      const page = await context.newPage()
      page.on('pageerror', e => guard.errors.push(e.message))
      // Never synthesize a reply. Only the exact reviewed start request may
      // reach this disposable runner, once and after the explicit click.
      await page.route(/^https?:/, route => {
        const request = route.request()
        const { origin, pathname } = new URL(request.url())
        if (origin !== env.PO_TEST_URL) {
          guard.errors.push('external browser request')
          return route.abort()
        }
        if (request.resourceType() === 'script' && !pathname.startsWith('/next/')) guard.errors.push(pathname)
        if (pathname.startsWith('/api/') && /^(POST|PUT|PATCH|DELETE)$/.test(request.method())) {
          const attempt = { phase: guard.phase, method: request.method(), path: pathname }
          guard.writes.push(attempt)
          try {
            attempt.body = request.postDataJSON()
            assert.equal(guard.writes.length, 1)
            checkWrite(ids, attempt)
          } catch (e) {
            guard.errors.push(e.message)
            return route.abort()
          }
        }
        return route.continue()
      })
      const route = '/next/workspace/convergence/plans/' + ids.plan + '/runner'
      const [history] = await Promise.all([
        page.waitForResponse(r => r.request().method() === 'GET' && pathOf(r) === plans + ids.plan + '/runs'),
        page.goto(route)
      ])
      assert.equal(pathOf(page), route)
      assert.equal(history.status(), 200)
      assert.deepEqual(await history.json(), previous ? [previous] : [])
      if (phase === 'start') await submit(page, api, ids, guard)
      previous = await readBack(api, ids, previous)
      const row = page.locator('[data-run-id="' + ids.run + '"]')
      await row.filter({ hasText: /\bcompleted\b/i }).waitFor()
      assert.equal(await page.locator('[data-run-id]').count(), 1)
      const limit = async name => {
        const field = row.locator('[data-run-' + name + '-limit]')
        await field.waitFor()
        return field.innerText()
      }
      const observed = { id: await row.getAttribute('data-run-id'), text: await row.innerText(),
        usd: await limit('usd'), tokens: await limit('session') }
      checkVisible(observed, ids.run)
      readings.push({ phase, ...observed })
    } finally {
      await context.close()
    }
    assert.deepEqual(guard.errors, [])
    assert.equal(guard.writes.length, 1)
  }
  console.log(JSON.stringify({ operation: 'W076', plan: ids.plan, task: ids.task, project: ids.project,
    run: ids.run, writes: guard.writes.length, route: guard.writes[0].path, request: guard.writes[0].body.expected_plan,
    status: previous.status, triggeredBy: previous.triggered_by, limits: previous.limits,
    completedTasks: previous.completed_tasks, agentExecutions: 0, readings, restarts: 1 }))
}

module.exports = { checkPlan, checkStart, readBack, checkVisible }
if (require.main === module) {
  const ids = isolated()
  require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
    try { await qualify(browser, ids) } finally { await browser.close() }
  }).catch(error => { console.error(error); process.exitCode = 1 })
}
