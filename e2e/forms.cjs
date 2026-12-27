'use strict'
// Executed by form_runner.py in an empty, disposable workspace only.
// There is no request interception, injected app state, fixture API or DOM patch.
const assert = require('node:assert/strict')
const { randomUUID } = require('node:crypto')
const { readFileSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')
const { chromium, request } = require('playwright')

const phase = process.argv[2]
const env = process.env
assert(['write', 'read-and-clear', 'read-deleted'].includes(phase))
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_TEST_WORKSPACE, 'forms-proof')
assert.match(env.PO_TEST_URL, /^http:\/\/127\.0\.0\.1:\d+$/)
const url = env.PO_TEST_URL
const extended = env.PO_CORE_ONLY !== '1'
// Only the extended suite changes tasks during the second phase.
const oracleFile = join(env.PO_PROOF_DIR, extended && phase === 'read-deleted' ? 'edited-plan.json' : 'oracle.json')
const scope = '/workspace/forms-proof'
const projects = JSON.parse(env.PO_TEST_PROJECTS)
assert.deepEqual(projects.map(p => p.slug), ['this', 'this-harness', 'obrain', 'llama-obrain'])
const sorted = items => [...items].sort((a, b) => a.id.localeCompare(b.id))
const ids = projects.map(p => p.id)
assert.equal(new Set(ids).size, 4)
const clients = ['react', 'leptos']
const report = { phase, writes: [], forms: [], reads: [], rejected: [], dom: [] }
const execution = task => '/api/tasks/' + task.id + '/execution-project'
const target = explicit => ({
  project_id: explicit, effective_project_id: explicit ?? ids.at(-1), projects: sorted(projects),
})
const matchTarget = (actual, explicit) => {
  assert.deepEqual({ ...actual, projects: sorted(actual.projects) }, target(explicit))
}
let context, api
async function call(method, path, data, status = 200) {
  const r = await api.fetch(path, { method, data, maxRedirects: 0 })
  assert.equal(r.status(), status, method + ' ' + path + ' returned ' + r.status())
  if (status >= 400) report.rejected.push({ method, path, status })
  else if (status !== 204) return r.json()
}
const read = path => call('GET', path)
const exact = name => ({ name, exact: true })
const field = (root, label) => root.getByLabel(label, { exact: true })
const button = (root, label) => root.getByRole('button', exact(label))

async function screen(client, path, exercise, canNavigate = false) {
  const page = await context.newPage()
  const route = (client === 'leptos' ? '/next' : '') + scope + path
  const errors = []
  const mutations = []
  // Only test route paths, response codes and headings from this disposable
  // workspace. Never log response bodies, cookies or the generated login.
  const reads = []
  page.on('response', r => {
    const path = new URL(r.url()).pathname
    if (r.request().method() === 'GET' && path.startsWith('/api/')) {
      reads.push([path, r.status()])
    }
  })
  page.on('requestfailed', r => {
    const path = new URL(r.url()).pathname
    if (r.method() === 'GET' && path.startsWith('/api/')) reads.push([path, 'failed'])
  })
  page.on('pageerror', err => errors.push(err.message))
  page.on('request', req => {
    const path = new URL(req.url()).pathname
    if (/^\/api\/(plans|tasks|constraints|steps|decisions|notes|documents|feedback)(?:\/|$)/.test(path) && !['GET', 'OPTIONS'].includes(req.method())) {
      mutations.push(req)
    }
  })
  let expectedWrites = 0
  async function submit(trigger, method, path, body, status) {
    expectedWrites++
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url() === url + path && r.request().method() === method),
      trigger ? trigger.click() : Promise.resolve(),
    ])
    const req = response.request()
    assert.equal(response.status(), status, method + ' ' + path)
    const actual = req.postData() === null ? null : req.postDataJSON()
    assert.deepEqual(actual, body)
    report.writes.push({ client, method, path, body: actual, status })
    return status === 204 ? undefined : response.json()
  }
  try {
    console.error(phase, client, route)
    await page.goto(url + route, { waitUntil: 'domcontentloaded' })
    const result = await exercise(page, submit)
    const current = new URL(page.url())
    assert.equal(current.origin, url)
    if (!canNavigate) assert.equal(current.pathname, route.split('?')[0])
    else assert(current.pathname.startsWith((client === 'leptos' ? '/next' : '') + scope + '/'))
    assert.equal(mutations.length, expectedWrites, 'unexpected or repeated form submission')
    assert.deepEqual(errors, [], 'uncaught browser error')
    return result
  } catch (error) {
    const headings = await page.locator('h1').allTextContents().catch(() => [])
    console.error('screen failed', { phase, client, route, at: new URL(page.url()).pathname,
      headings, reads: reads.slice(-25), browserErrors: errors.length })
    throw error
  } finally {
    await page.close()
  }
}

async function planView(page, client, plan, artifacts = false) {
  await page.locator('h1').filter({ hasText: plan.title }).first().waitFor()
  if (artifacts && client === 'react') {
    await page.getByRole('tab', { name: /Artefacts/ }).click()
  }
}
async function create(client, plan, kind, expected) {
  const task = kind === 'tasks'
  const name = task ? 'Add task' : 'Add constraint'
  const path = '/api/plans/' + plan.id + '/' + kind
  const project = row => Object.fromEntries(['id', ...Object.keys(expected)].map(k => [k, row[k]]))
  const rows = async () => {
    const whole = await read('/api/plans/' + plan.id)
    return sorted(whole[kind].map(row => project(task ? row.task : row)))
  }
  return screen(client, '/plans/' + plan.id, async (page, submit) => {
    await planView(page, client, plan, !task)
    await button(page, name).first().click()
    const dialog = page.getByRole('dialog', exact(name))
    const trigger = dialog.locator('button[type="submit"]')
    const before = await rows()
    assert.deepEqual(before, sorted(plan[kind]))
    await trigger.click()
    await dialog.getByText('Description is required', { exact: true }).waitFor()
    assert.deepEqual(await rows(), before, 'failed form validation changed the plan')
    await field(dialog, 'Description').fill(expected.description)
    let wire = expected
    if (task) {
      await field(dialog, 'Title').fill(expected.title)
      await field(dialog, 'Tags').fill(expected.tags.join(', '))
      if (client === 'react') {
        await field(dialog, 'Priority').fill(String(expected.priority))
        await field(dialog, 'Estimated Complexity').fill(String(expected.estimated_complexity))
      } else {
        await field(dialog, 'Priority').selectOption(String(expected.priority))
        await field(dialog, 'Est. Complexity').selectOption(String(expected.estimated_complexity))
        // Rust serializes unfilled Option fields as null. React omits them.
        wire = { ...expected, acceptance_criteria: null, affected_files: null,
          depends_on: null, steps: null, due_date: null, estimated_minutes: null }
      }
    } else if (client === 'react') {
      await dialog.getByRole('combobox', exact('Type')).click()
      await page.getByRole('option', exact('Testing')).click()
      await field(dialog, 'Enforced by').fill(expected.enforced_by)
    } else {
      await field(dialog, 'Type').selectOption('testing')
      await field(dialog, 'Checked by').fill(expected.enforced_by)
    }
    const result = await submit(trigger, 'POST', path, wire, 200)
    await dialog.waitFor({ state: 'hidden' })
    assert.match(result.id, /^[0-9a-f-]{36}$/)
    const saved = { ...expected, id: result.id }
    assert.deepEqual(project(result), saved)
    const immediate = await rows()
    assert.deepEqual(immediate, sorted([...before, saved]))
    report.forms.push({ client, operation: task ? 'src/services/plans.ts:65' : 'src/services/plans.ts:77',
      validation: 'empty description blocked locally', before, response: project(result), immediate })
    return saved
  })
}

async function verifyTarget(task, explicit) {
  const state = await read(execution(task))
  matchTarget(state, explicit)
  const place = await read('/api/tasks/' + task.id + '/plan')
  assert.equal(place.project.id, state.effective_project_id)
  report.reads.push({ task: task.id, explicit: state.project_id, effective: place.project.id })
}

async function taskView(client, task, before, after = undefined) {
  await verifyTarget(task, before)
  await screen(client, '/tasks/' + task.id, async (page, submit) => {
    const select = field(page, 'Execution project')
    const save = button(page, 'Save execution project')
    async function check(explicit) {
      const expectedName = projects.find(p => p.id === target(explicit).effective_project_id).name
      await save.locator('..').locator('p').and(page.getByText(expectedName, { exact: true })).waitFor()
      await select.waitFor()
      await page.waitForFunction(expected => {
        const input = [...document.querySelectorAll('label')]
          .find(l => l.textContent.trim() === 'Execution project')?.control
        const save = [...document.querySelectorAll('button')]
          .find(b => b.textContent.trim() === 'Save execution project')
        return input && input.value === expected && !input.disabled && save?.disabled
      }, explicit ?? '')
      if (client === 'react') assert.equal(await select.getAttribute('id'), 'execution-project-' + task.id)
      else assert.equal(await page.locator('.po-model').getByLabel('Execution project').count(), 1)
      const choices = await select.locator('option').evaluateAll(options => options.map(o => o.value))
      assert.deepEqual(choices.sort(), ['', ...ids].sort())
      assert.equal(await select.inputValue(), explicit ?? '')
      assert(await save.isDisabled(), 'unchanged form must be disabled')
      report.dom.push({ client, task: task.id, explicit, name: expectedName })
    }
    await check(before)
    if (after === undefined) return
    const path = execution(task)
    const method = after ? 'PUT' : 'DELETE'
    await select.selectOption(after ?? '')
    let acknowledged = false
    page.on('response', r => {
      if (r.url() === url + path && r.request().method() === method && r.status() === 204) acknowledged = true
    })
    const [reread] = await Promise.all([
      page.waitForResponse(r => acknowledged && r.url() === url + path && r.request().method() === 'GET'),
      submit(save, method, path, after ? { project_id: after } : null, 204),
    ])
    assert.equal(reread.status(), 200)
    matchTarget(await reread.json(), after)
    await check(after)
    await verifyTarget(task, after)
  })
}

async function seed() {
  const plans = await read('/api/plans?workspace_slug=forms-proof')
  assert.equal(plans.total, 0, 'nonempty workspace')
  const title = 'Across four projects ' + randomUUID().slice(0, 8)
  const { id } = await call('POST', '/api/plans', {
    title, description: 'Forms on native Obrain', project_id: ids[0],
  })
  const plan = { id, title, projects, tasks: [], constraints: [] }
  const path = '/api/plans/' + id
  for (const project_id of ids.slice(1)) {
    await call('PUT', path + '/project', { project_id }, 204)
  }
  for (const [i, project] of projects.entries()) {
    const task = await create(clients[i % 2], plan, 'tasks', {
      title: 'Update ' + project.slug, description: 'Changes for ' + project.slug,
      tags: ['global', 'tag' + i], priority: i + 1, estimated_complexity: 10 - i,
    })
    if (i) {
      await call('POST', '/api/tasks/' + task.id + '/dependencies',
        { depends_on: [plan.tasks[i - 1].id] }, 204)
    }
    plan.tasks.push(task)
  }
  for (const client of clients) {
    plan.constraints.push(await create(client, plan, 'constraints', {
      constraint_type: 'testing', description: 'Verify ' + client, enforced_by: 'CI ' + client,
    }))
  }
  await call('POST', path + '/constraints', { ...withoutId(plan.constraints[0]), severity: 'critical' }, 422)
  for (const [i, task] of plan.tasks.entries()) {
    await taskView(clients[i % 2], task, null, ids[i])
    await call('PUT', execution(task), { project_id: randomUUID() }, 400)
  }
  writeFileSync(oracleFile, JSON.stringify(plan), { flag: 'wx' })
  return plan
}
function withoutId({ id, ...fields }) { return fields }

async function verify(plan, assigned) {
  assert.deepEqual(plan.projects, projects)
  const path = '/api/plans/' + plan.id
  const whole = await read(path)
  assert.equal(whole.plan.title, plan.title)
  assert.equal(whole.plan.project_id, ids.at(-1))
  assert.deepEqual(sorted(await read(path + '/project')), sorted(projects))
  assert.deepEqual(sorted(whole.constraints), sorted(plan.constraints))
  assert.deepEqual(whole.tasks.map(t => t.task.id).sort(), plan.tasks.map(t => t.id).sort())
  for (const [i, expected] of plan.tasks.entries()) {
    const full = await read('/api/tasks/' + expected.id)
    for (const [key, val] of Object.entries(expected)) assert.deepEqual(full.task[key], val, key)
    assert.deepEqual(full.depends_on, i ? [plan.tasks[i - 1].id] : [])
    for (const client of clients) await taskView(client, expected, assigned ? ids[i] : null)
  }
  for (const client of clients) {
    await screen(client, '/plans/' + plan.id, async page => {
      await planView(page, client, plan, true)
      for (const c of plan.constraints) {
        await page.getByText(c.description, { exact: true }).waitFor()
        await page.getByText('by ' + c.enforced_by, { exact: true }).waitFor()
        report.dom.push({ client, constraint: c.id, enforced_by: c.enforced_by })
      }
    })
  }
}

async function main() {
  const browser = await chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM })
  try {
    report.chromium = browser.version()
    context = await browser.newContext({ locale: 'en-US', viewport: { width: 1250, height: 800 } })
    const login = await context.request.post(url + '/auth/login', {
      data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0,
    })
    assert(login.ok(), 'test login failed')
    const { token } = await login.json()
    assert(token)
    api = await request.newContext({ baseURL: url, extraHTTPHeaders: { Authorization: 'Bearer ' + token } })
    const plan = phase === 'write' ? await seed() : JSON.parse(readFileSync(oracleFile, 'utf8'))
    await verify(plan, phase !== 'read-deleted')
    if (phase === 'read-and-clear') {
      // The other client clears each original choice. Removing an override must
      // retain the inherited project, plan membership and dependency chain.
      for (const [i, task] of plan.tasks.entries()) {
        await taskView(clients[(i + 1) % 2], task, ids[i], null)
      }
    }
    assert.equal(report.writes.length, { write: 10, 'read-and-clear': 4, 'read-deleted': 0 }[phase])
    if (extended) await require('./additional.cjs')({
      phase, plan, projects, report, read, api, call, screen, clients, button, field, exact, scope,
      directory: env.PO_PROOF_DIR,
    })
    if (extended && env.PO_TEST_SPACES === '1') {
      report.spaces = await require('./spaces.cjs')({
        phase, context, api, directory: env.PO_PROOF_DIR, url,
      })
    }
    report.checked_tasks = plan.tasks.length
    report.plan = plan
    console.log(JSON.stringify(report))
  } finally {
    await api?.dispose()
    await browser.close()
  }
}
main().catch(err => { console.error(err); process.exitCode = 1 })
