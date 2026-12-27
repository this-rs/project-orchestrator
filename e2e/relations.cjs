// Only the disposable Obrain profile started by e2e/launch.py --leptos-only.
// Exercise the same objective through a plan and a direct task link. Losing
// or removing the latter must not change the former.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { setTimeout: sleep } = require('node:timers/promises')
const { dirname } = require('node:path')
const exec = require('node:util').promisify(require('node:child_process').execFile)
const { installGate } = require('./ws-gate.cjs')

const env = process.env
const baseURL = env.PO_TEST_URL
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.equal(new URL(baseURL).hostname, '127.0.0.1')
assert.equal(dirname(env.PO_TEST_RESTART), env.TMPDIR)
const workspace = env.PO_TEST_WORKSPACE
const root = '/next/workspace/' + workspace + '/'
const errors = [], writes = [], losses = []
const timeout = 45000

async function until(condition, message) {
  const end = Date.now() + timeout
  while (!(await condition())) {
    assert(Date.now() < end, message)
    await sleep(100)
  }
}

async function signIn(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  context.on('page', p => p.on('pageerror', e => errors.push(e.message)))
  const page = await context.newPage()
  await page.goto('/next/')
  await page.locator('input[type=email]').fill(env.PO_TEST_EMAIL)
  await page.locator('input[type=password]').fill(env.PO_TEST_PASSWORD)
  const [login] = await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/auth/login')),
    page.locator('button[type=submit]').click(),
  ])
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  await page.locator('a[href="' + root + 'overview"]').waitFor()
  const request = async (path, data) => {
    const method = data === undefined ? 'GET' : 'POST'
    const response = await context.request.fetch(path, { method, headers, data })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    const body = await response.text()
    return body ? JSON.parse(body) : undefined
  }
  return { context, page, request }
}

const ids = items => items.map(item => item.id).sort()
const same = (values, expected) => JSON.stringify(values) === JSON.stringify(expected)
const taskPath = task => '/api/tasks/' + task.id + '/objectives'
const href = item => root + (item.project_id ? 'project-milestones/' : 'milestones/') + item.id
const api = item => '/api/' + (item.project_id ? 'milestones/' : 'workspace-milestones/') + item.id

async function open(page, task) {
  await page.goto(root + 'tasks/' + task.id)
  await page.getByRole('heading', { name: task.title, exact: true }).waitFor()
  await page.getByRole('button', { name: 'Link an objective', exact: true }).waitFor()
}

async function rendered(page, expected) {
  if (!expected.length) {
    await page.getByText('Not in any objective by itself: it counts in those of its plan.', { exact: true }).waitFor()
  }
  const anchors = page.locator('.po-page .po-row-link[href*="/milestones/"], .po-page .po-row-link[href*="/project-milestones/"]')
  const wanted = expected.map(o => [href(o), o.title]).sort()
  await until(async () => same(await anchors.evaluateAll(list =>
    list.map(a => [a.getAttribute('href'), a.textContent.trim()]).sort()), wanted), 'incorrect objective links in the DOM')
}

async function persisted(client, plan, task, inherited, direct) {
  assert.deepEqual(ids(await client.request('/api/plans/' + plan.id + '/objectives')), [inherited.id])
  assert.deepEqual(ids(await client.request(taskPath(task))), ids(direct))
  await rendered(client.page, direct)
}

async function change(page, task, item, method, before) {
  const add = method === 'POST'
  const path = api(item) + '/tasks' + (add ? '' : '/' + task.id)
  let button
  if (add) {
    await page.getByRole('button', { name: 'Link an objective', exact: true }).click()
    const select = page.getByRole('combobox', { name: 'Objective', exact: true })
    await select.selectOption(item.id)
    for (const known of before) {
      assert.equal(await select.locator('option[value="' + known.id + '"]').count(), 0)
    }
    button = page.getByRole('button', { name: 'Link', exact: true })
  } else {
    const row = page.locator('.po-page .po-row').filter({
      has: page.locator('a[href="' + href(item) + '"]'),
    })
    await row.locator('.po-row-menu').click()
    button = row.getByRole('menuitem', { name: 'Unlink', exact: true })
  }
  const [response] = await Promise.all([
    page.waitForResponse(r => new URL(r.url()).pathname === path && r.request().method() === method),
    button.click(),
  ])
  assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
  if (add) {
    assert.deepEqual(response.request().postDataJSON(), { task_id: task.id })
    await page.locator('#po-form').waitFor({ state: 'detached' })
  }
  writes.push({ method, path })
}

// This registers a commit record in the graph only. No Git repository,
// files or sync request participate in this operation.
const commit = { hash: '7c03'.repeat(10), author: 'Local test author',
  message: 'Keep both relationships', timestamp: '2026-01-02T03:04:05Z' }
const links = task => '/api/tasks/' + task.id + '/commits'
const commitWrites = []
async function register(client, task) {
  const { page, request } = client
  assert.deepEqual(await request(links(task)), [])
  await page.getByRole('button', { name: 'Link commit', exact: true }).click()
  const form = page.locator('dialog[open]')
  await form.getByLabel('Commit SHA', { exact: true }).fill(commit.hash)
  await form.getByLabel('Register metadata before linking').check()
  await form.getByLabel('Message', { exact: true }).fill(commit.message)
  await form.getByLabel('Author', { exact: true }).fill(commit.author)
  await form.getByLabel('Commit date (RFC 3339)').fill(commit.timestamp)
  const watch = path => page.waitForResponse(r => r.request().method() === 'POST' && new URL(r.url()).pathname === path)
  const record = r => {
    const path = new URL(r.url()).pathname
    if (r.method() === 'POST' && [links(task), '/api/commits'].includes(path)) commitWrites.push(path)
  }
  page.on('request', record)
  const [created, linked] = await Promise.all([
    watch('/api/commits'), watch(links(task)), form.getByRole('button', { name: 'Link', exact: true }).click()
  ])
  assert.equal(created.status(), 200)
  assert.deepEqual(created.request().postDataJSON(), commit)
  assert.deepEqual(await created.json(), { ...commit, sync_triggered: false })
  assert.equal(linked.status(), 204)
  assert.deepEqual(linked.request().postDataJSON(), { commit_hash: commit.hash })
  await form.waitFor({ state: 'hidden' })
  assert.deepEqual(commitWrites, ['/api/commits', links(task)])
  page.off('request', record)
}

async function checkCommit({ page, request }, task) {
  assert.deepEqual(await request(links(task)), [commit])
  await page.getByText(commit.message, { exact: true }).waitFor()
  await page.getByText(commit.author, { exact: true }).waitFor()
  await page.getByText(commit.hash.slice(0, 7), { exact: true }).waitFor()
}

async function run(browser) {
  const first = await signIn(browser)
  const project_id = env.PO_TEST_PROJECT
  const plan = await first.request('/api/plans', { title: 'Linked release', project_id, description: 'fixture' })
  const task = await first.request('/api/plans/' + plan.id + '/tasks', { title: 'Linked task', description: 'fixture' })
  const own = await first.request('/api/projects/' + project_id + '/milestones', { title: 'Project goal' })
  const shared = await first.request('/api/workspaces/' + workspace + '/milestones', { title: 'Workspace goal', tags: [] })
  assert.equal(own.project_id, project_id)
  assert(!shared.project_id)
  await first.request(api(own) + '/plans', { plan_id: plan.id })
  await open(first.page, task)
  await register(first, task)
  await checkCommit(first, task)
  await persisted(first, plan, task, own, [])

  const peer = await first.context.newPage()
  const gate = installGate(peer)
  const pending = new Set()
  let reads = 0
  const objectiveRead = req => req.method() === 'GET' && new URL(req.url()).pathname === taskPath(task)
  peer.on('request', r => {
    if (objectiveRead(r)) {
      pending.add(r)
      reads++
    }
  })
  for (const event of ['requestfailed', 'requestfinished']) peer.on(event, r => pending.delete(r))
  await gate.ready
  await open(peer, task)
  await until(() => gate.auth === 1 && gate.idle(), 'no ready peer WebSocket')
  await rendered(peer, [])
  const nav = []
  peer.on('framenavigated', frame => nav.push(frame.url()))
  let direct = []
  for (const [item, method] of [[own, 'POST'], [shared, 'POST'], [own, 'DELETE']]) {
    const prior = direct
    direct = method === 'POST' ? [...prior, item] : prior.filter(x => x.id !== item.id)
    await until(() => !pending.size, 'previous read unfinished')
    const baseline = reads
    gate.epoch = gate.auth
    gate.types = new Set([item.project_id ? 'milestone' : 'workspace_milestone'])
    gate.dropped = 0
    gate.ids.clear()
    gate.lose = true
    await change(first.page, task, item, method, prior)
    await until(() => gate.ids.has(item.id), 'did not drop the intended objective change')
    await persisted(first, plan, task, own, direct)
    await rendered(peer, prior)
    assert.equal(reads, baseline, 'observer read before the loss signal')
    const fresh = peer.waitForRequest(objectiveRead, { timeout })
    gate.miss()
    const result = await (await fresh).response()
    assert(result?.ok())
    assert.equal(await result.finished(), null)
    assert.deepEqual(ids(await result.json()), ids(direct))
    await rendered(peer, direct)
    assert.equal(gate.auth, 1)
    assert.deepEqual(gate.errors, [])
    assert.deepEqual(nav, [])
    losses.push({ entity: item.id, dropped: gate.dropped, direct: ids(direct) })
  }
  assert.equal(gate.signals, 3)
  await first.context.close()
  await exec(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const after = await signIn(browser)
  await open(after.page, task)
  await checkCommit(after, task)
  await persisted(after, plan, task, own, [shared])
  await change(after.page, task, shared, 'DELETE', [shared])
  await persisted(after, plan, task, own, [])
  await after.context.close()
  await exec(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const last = await signIn(browser)
  await open(last.page, task)
  await checkCommit(last, task)
  await persisted(last, plan, task, own, [])
  assert.deepEqual(errors, [])
  console.log(JSON.stringify({ test: 'direct task objectives independent from plan membership',
    commitWrites, commit, task: task.id, plan: plan.id, inherited: own.id, writes, losses, restarts: 2 }))
}

;(async () => {
  const browser = await chromium.launch({ executablePath: env.PO_CHROMIUM || undefined })
  try { await run(browser) } finally { await browser.close() }
})().catch(error => { console.error(error); process.exitCode = 1 })
