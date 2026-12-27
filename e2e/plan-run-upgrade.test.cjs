'use strict'
// Synthetic inputs only. Importing the browser oracle performs no I/O.
const test = require('node:test')
const assert = require('node:assert/strict')
const { checkStart, checkPlan, readBack, checkVisible } = require('./plan-run-upgrade.cjs')

const id = n => '12345678-4321-4123-a000-00000000000' + n
const ids = { project: id(1), plan: id(2), task: id(3), run: id(4), cwd: '/temporary/project' }
const plan = '/api/plans/' + ids.plan
const run = '/api/runs/' + ids.run
const task = '/api/tasks/' + ids.task

function launch() {
  const write = {
    method: 'POST', path: plan + '/run', phase: 'confirmed',
    body: {
      cwd: ids.cwd, project_slug: 'ws-proof', triggered_by: 'manual', max_cost_usd: 2.5, max_tokens: 44,
      expected_plan: {
        primary_project_id: ids.project, multi_project: false,
        tasks: [{ task_id: ids.task, project_id: ids.project, status: 'completed', depends_on: [] }]
      }
    }
  }
  return { writes: [write], code: 202, result: { run_id: ids.run, plan_id: ids.plan, total_tasks: 1, total_waves: 1 } }
}

function snapshot(status = 'completed') {
  const saved = {
    run_id: ids.run, plan_id: ids.plan, project_id: ids.project, status: 'completed',
    triggered_by: 'manual', cwd: ids.cwd, total_tasks: 1, completed_tasks: [ids.task], failed_tasks: [],
    active_agents: [], cost_usd: 0, tokens_used: 0, started_at: '2026-01-01T10:00:00Z',
    completed_at: '2026-01-01T10:00:02Z', limits: { budget: { max_cost_usd: 2.5, max_tokens: null }, session_max_tokens: 44 }
  }
  const project = { id: ids.project, slug: 'ws-proof' }
  return {
    '/api/projects/ws-proof': { ...project, root_path: ids.cwd },
    [plan]: {
      plan: { id: ids.plan, project_id: ids.project, title: 'W076 finished wave', status },
      tasks: [{ task: { id: ids.task, status: 'completed' }, depends_on: [] }]
    },
    [task + '/plan']: { task_id: ids.task, plan_id: ids.plan, project },
    [plan + '/project']: [project],
    [plan + '/waves']: {
      summary: { total_waves: 1, total_tasks: 1 },
      waves: [{ tasks: [{ id: ids.task, status: 'completed', depends_on: [], affected_files: [] }] }]
    },
    [run]: saved, [plan + '/runs']: [structuredClone(saved)], [run + '/agent-executions']: []
  }
}

const submit = input => checkStart(ids, input.writes, input.code, input.result)
const row = { id: ids.run, text: 'completed · 1/1 · 0 Failed', usd: 'USD 2.50', tokens: '44 tokens' }

test('a single manual confirmation and the unchanged run after reopening', async () => {
  const before = snapshot('approved')
  await checkPlan(path => before[path], ids, 'approved')
  assert.equal(submit(launch()), ids.run)
  const data = snapshot()
  const saved = await readBack(path => data[path], ids)
  const reopened = snapshot()
  assert.deepEqual(await readBack(path => reopened[path], ids, saved), saved)
  checkVisible(row, ids.run)
})

for (const [name, change] of [
  ['navigation', s => { s.writes[0].phase = 'navigation' }],
  ['cancel', s => { s.writes[0].phase = 'cancel' }],
  ['invalid limit', s => { s.writes[0].phase = 'invalid-tokens' }],
  ['missing write', s => { s.writes = [] }],
  ['duplicate write', s => s.writes.push(s.writes[0])],
  ['wrong URL', s => { s.writes[0].path = '/api/plans/another/run' }],
  ['wrong checkout', s => { s.writes[0].body.cwd = '.' }],
  ['provider selection', s => { s.writes[0].body.provider = 'external' }],
  ['unbounded budget', s => { s.writes[0].body.max_cost_usd = 0 }],
  ['lost session cap', s => { delete s.writes[0].body.max_tokens }],
  ['omitted review', s => { delete s.writes[0].body.expected_plan }],
  ['another project', s => { s.writes[0].body.expected_plan.tasks[0].project_id = id(7) }],
  ['different membership', s => { s.writes[0].body.expected_plan.multi_project = true }],
  ['unreviewed dependency', s => { s.writes[0].body.expected_plan.tasks[0].depends_on.push(id(8)) }],
  ['uncompleted task', s => { s.writes[0].body.expected_plan.tasks[0].status = 'pending' }],
  ['wrong HTTP result', s => { s.code = 200 }],
  ['different plan', s => { s.result.plan_id = id(8) }],
  ['nil run identifier', s => { s.result.run_id = '00000000-0000-0000-0000-000000000000' }],
  ['reused identifier', s => { s.result.run_id = ids.task }],
  ['additional wave', s => { s.result.total_waves = 2 }]
]) {
  test('rejects start with ' + name, () => {
    const input = launch()
    change(input)
    assert.throws(() => submit(input), assert.AssertionError)
  })
}

for (const [name, change] of [
  ['foreign root', data => { data['/api/projects/ws-proof'].root_path = '/' }],
  ['additional project', data => data[plan + '/project'].push({ id: id(6), slug: 'other' })],
  ['reassigned task', data => { data[task + '/plan'].project = { id: id(9) } }],
  ['extra work', data => data[plan].tasks.push(data[plan].tasks[0])],
  ['pending wave', data => { data[plan + '/waves'].waves[0].tasks[0].status = 'pending' }],
  ['listed file', data => data[plan + '/waves'].waves[0].tasks[0].affected_files.push('source.rs')],
  ['wrong task', data => { data[plan + '/waves'].waves[0].tasks[0].id = id(5) }],
  ['duplicate run', data => data[plan + '/runs'].push(data[run])],
  ['missing history', data => { data[plan + '/runs'] = [] }],
  ['agent execution', data => data[run + '/agent-executions'].push({ task_id: ids.task })]
]) {
  test('rejects ' + name, async () => {
    const data = snapshot()
    change(data)
    await assert.rejects(readBack(path => data[path], ids), assert.AssertionError)
  })
}

for (const [name, change] of [
  ['lost completed task', saved => { saved.completed_tasks = [] }],
  ['changed budget', saved => { saved.limits.budget.max_cost_usd = 25 }],
  ['inverted token limits', saved => { saved.limits.budget.max_tokens = 44; saved.limits.session_max_tokens = null }],
  ['incurred usage', saved => { saved.tokens_used = 1 }],
  ['lost end time', saved => { saved.completed_at = null }],
  ['active agent', saved => { saved.active_agents = [{ task_id: ids.task }] }]
]) {
  test('rejects matching but invalid detail and list with ' + name, async () => {
    const data = snapshot()
    change(data[run])
    data[plan + '/runs'] = [structuredClone(data[run])]
    await assert.rejects(readBack(path => data[path], ids), assert.AssertionError)
  })
}

test('reopening cannot silently replace the original timestamps', async () => {
  const data = snapshot()
  const before = structuredClone(data[run])
  before.started_at = '2025-12-01T12:00:00Z'
  await assert.rejects(readBack(path => data[path], ids, before), assert.AssertionError)
})

test('the visible row must show the exact run, completion, counts and both limits', () => {
  for (const wrong of [
    { id: id(6) }, { text: 'completed_with_errors 1/1' }, { text: 'running 1/1' },
    { text: 'completed 11/11' }, { usd: '12.50' }, { usd: '2.51' }, { tokens: '144' }, { tokens: '' }
  ]) assert.throws(() => checkVisible({ ...row, ...wrong }, ids.run), assert.AssertionError)
})
