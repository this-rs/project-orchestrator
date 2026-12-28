// Two Leptos lists with independent filters on the disposable launch.py base.
// Use explicit dates to know the order before consulting the HTTP read model.
const assert = require('node:assert/strict')
const { setTimeout: sleep } = require('node:timers/promises')
const { chromium } = require('playwright')
const { installGate } = require('./ws-gate.cjs')

const { env } = process
const baseURL = env.PO_TEST_URL
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.equal(new URL(baseURL).hostname, '127.0.0.1')
const project = env.PO_TEST_PROJECT
const slug = env.PO_TEST_WORKSPACE
const root = '/next/workspace/' + slug
const workspace = '/api/workspaces/' + slug
const list = workspace + '/objectives'
const errors = [], evidence = []
const timeout = 45000
const due = n => new Date(Date.UTC(2031, 0, 1 + n)).toISOString()

async function until(condition, message) {
  const end = Date.now() + timeout
  while (!condition()) {
    assert(Date.now() < end, message)
    await sleep(100)
  }
}

async function writer(context) {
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
  await page.locator('a[href="' + root + '/overview"]').waitFor()
  await page.close()
  return async (method, path, data) => {
    const response = await context.request.fetch(path, { method, headers, data, timeout })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    const body = await response.text()
    return body ? JSON.parse(body) : undefined
  }
}

const items = new Map()
const endpoint = item => '/api/' + (item.own ? 'milestones/' : 'workspace-milestones/') + item.id
async function create(request, day, own, title = 'Proof ' + day) {
  const path = own ? '/api/projects/' + project : workspace
  const data = { title, target_date: due(day) }
  const created = await request('POST', path + '/milestones', data)
  assert(created.id && !items.has(day))
  if (own) assert.equal(created.project_id, project)
  else assert(created.workspace_id)
  items.set(day, { id: created.id, own, status: 'open', ...data })
  return created.id
}
async function mutate(request, key, changes) {
  const item = items.get(key)
  await request(changes ? 'PATCH' : 'DELETE', endpoint(item), changes)
  if (changes) Object.assign(item, changes)
  else items.delete(key)
  return item.id
}

// Cross-check the independently predicted order with different API page
// boundaries from the browser. Titles, ids, status and scope must all agree.
async function expected(request, view) {
  const wanted = [...items.values()].filter(item => item.status === 'open' &&
    item.title.toLowerCase().includes('proof') && (!view.projectOnly || item.own))
    .sort((a, b) => Date.parse(a.target_date) - Date.parse(b.target_date))
  const rows = []
  for (let offset = 0; offset < wanted.length; offset += 37) {
    const query = new URLSearchParams({ ...view.filter, offset, limit: 37 })
    const page = await request('GET', list + '?' + query)
    assert.equal(page.total, wanted.length)
    assert.equal(page.items.length, Math.min(37, wanted.length - offset))
    rows.push(...page.items)
  }
  assert.deepEqual(rows.map(o => [o.id, o.title, o.status, o.project_id || null, Date.parse(o.target_date)]),
    wanted.map(o => [o.id, o.title, o.status, o.own ? project : null, Date.parse(o.target_date)]))
  return wanted.map(o => [root + (o.own ? '/project-milestones/' : '/milestones/') + o.id, o.title])
}

async function rendered(view, wanted) {
  const { page } = view
  await page.waitForFunction(rows => {
    const links = Array.from(document.querySelectorAll('.po-page .po-row-link'), a =>
      [a.getAttribute('href'), a.textContent.trim()])
    return document.querySelector('.po-page-count')?.textContent.trim() === String(rows.length) &&
      JSON.stringify(links) === JSON.stringify(rows)
  }, wanted, { timeout })
  assert.equal(await page.evaluate(() => performance.timeOrigin), view.origin)
  assert.equal(page.url(), view.url)
}

async function observe(context, request, projectOnly) {
  const page = await context.newPage()
  const gate = installGate(page)
  const query = new URLSearchParams({ q: 'proof', status: 'open' })
  const filter = { search: 'proof', status: 'open' }
  if (projectOnly) {
    query.set('of', project)
    filter.project_id = project
  }
  const reads = [], pending = new Set()
  page.on('request', req => {
    const url = new URL(req.url())
    if (url.pathname !== list || req.method() !== 'GET') return
    pending.add(req)
    reads.push({ req, params: url.searchParams, checkpoint: gate.checkpoints, sequence: gate.checkpoint })
  })
  for (const event of ['requestfailed', 'requestfinished']) page.on(event, r => pending.delete(r))
  await gate.ready
  await page.goto(root + '/milestones?' + query)
  const view = { page, gate, projectOnly, filter, reads, pending,
    url: page.url(), origin: await page.evaluate(() => performance.timeOrigin) }
  const initial = await expected(request, view)
  for (let shown = 50; shown < initial.length; shown += 50) {
    await page.locator('.po-page .po-row-link').nth(shown - 1).waitFor()
    await page.locator('.po-more').scrollIntoViewIfNeeded()
  }
  await rendered(view, initial)
  await until(() => gate.auth === 1 && gate.idle() && !pending.size, 'no settled objective list')
  view.visible = initial
  return view
}

async function recover(view, request, ids, checkpoint) {
  const { gate, reads, pending, visible, filter, projectOnly } = view
  await until(() => ids.every(id => gate.ids.has(id)), 'expected objective updates were not dropped')
  const rows = await expected(request, view)
  assert.notDeepEqual(rows, visible)
  await rendered(view, visible)
  assert.equal(reads.length, view.start, 'an early GET could mask missing recovery')
  const before = gate.checkpoints
  assert.equal(gate.connections.size, 1)
  const sequence = [...gate.connections][0].last
  if (checkpoint) gate.lose = false // A real server checkpoint exposes the lost suffix.
  else gate.miss()
  await rendered(view, rows)
  await until(() => !pending.size, 'objective recovery did not settle')
  const fresh = reads.slice(view.start)
  for (const { req, params, checkpoint: at, sequence: seen } of fresh) {
    if (checkpoint) {
      assert(at > before, 'read preceded the server checkpoint')
      assert.equal(seen, sequence, 'checkpoint does not cover the dropped suffix')
    }
    for (const [key, value] of Object.entries(filter)) assert.equal(params.get(key), value)
    const result = await req.response()
    assert(result?.ok(), 'missing recovery response')
    const { total, items } = await result.json()
    const offset = Number(params.get('offset'))
    assert.equal(total, rows.length)
    assert.deepEqual(items.map(o => [o.id, o.title]), rows.slice(offset, offset + Number(params.get('limit')))
      .map(([href, title]) => [href.split('/').at(-1), title]))
  }
  const offsets = fresh.map(r => Number(r.params.get('offset')))
  assert(offsets.includes(0), 'no fresh first page')
  if (rows.length > 100) assert(offsets.includes(100), 'lost the second API page')
  assert.equal(gate.auth, 1)
  assert.deepEqual(gate.errors, [])
  view.visible = rows
  evidence.push({ projectOnly, checkpoint, sequence, count: rows.length, offsets, dropped: gate.dropped })
}

async function run(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  context.on('page', p => p.on('pageerror', e => errors.push(e.message)))
  const request = await writer(context)
  for (let start = 0; start < 108; start += 4) {
    await Promise.all([0, 1, 2, 3].map(i => create(request, start + i, !(i % 2))))
  }
  await create(request, -1, true, 'Excluded by search')
  const views = [await observe(context, request, false), await observe(context, request, true)]
  const update = (key, changes) => mutate(request, key, changes)
  const remove = key => mutate(request, key)
  const rounds = [
    () => [create(request, -5, true), remove(11), update(104, { target_date: due(-4) }), update(6, { status: 'closed' })],
    () => [create(request, 109, false), remove(0), update(1, { title: 'Outside' }), update(6, { status: 'open' })],
    () => [remove(104), remove(105), update(50, { title: 'Proof revised', target_date: due(140) }), update(1, { title: 'Proof returned' })],
  ]
  for (const [index, round] of rounds.entries()) {
    for (const view of views) {
      const { gate } = view
      assert.equal(view.pending.size, 0)
      view.start = view.reads.length
      gate.epoch = gate.auth
      gate.ids.clear()
      gate.dropped = 0
      gate.types = new Set(['milestone', 'workspace_milestone'])
      gate.lose = true
    }
    const ids = await Promise.all(round())
    assert.equal(new Set(ids).size, 4)
    await Promise.all(views.map(view => recover(view, request, ids, index === 1)))
  }
  assert.deepEqual(errors, [])
  console.log(JSON.stringify({ test: 'objective list order, search, project and status filters after loss', evidence }))
}

;(async () => {
  const browser = await chromium.launch({ executablePath: env.PO_CHROMIUM || undefined })
  try { await run(browser) } finally { await browser.close() }
})().catch(error => { console.error(error); process.exitCode = 1 })
