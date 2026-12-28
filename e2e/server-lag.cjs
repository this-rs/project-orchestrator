'use strict'
// Started by the native overflow harness. No frame interception, request
// routing, simulated disconnections, or client-side recovery triggers.
const assert = require('node:assert/strict')
const { chromium, request } = require('playwright')
const { createInterface } = require('node:readline')
const { setTimeout: delay } = require('node:timers/promises')
const { env } = process
const ui = env.PO_TEST_URL, writer = env.PO_TEST_WRITER
const slug = 'convergence', path = '/next/workspace/' + slug + '/notes'
const kinds = ['tip', 'gotcha']
const ledger = new Map()
const input = createInterface({ input: process.stdin, terminal: false })
const lines = input[Symbol.asyncIterator]()
let api, project, step = 'startup'

// Only this protocol and the final machine-readable result go to stdout.
async function exchange(out, expected) {
  let timer
  try {
    process.stdout.write(out + '\n')
    const limit = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('timeout awaiting ' + expected)), 30000)
    })
    const line = await Promise.race([lines.next(), limit])
    assert(!line.done && line.value === expected, 'expected ' + expected)
  } finally { clearTimeout(timer) }
}

async function call(method, path, data, status) {
  const response = await api.fetch(path, { method, data, maxRedirects: 0, timeout: 45000 })
  assert(status ? response.status() === status : response.ok(), method + ' ' + path + ' gave ' + response.status())
  if (status === 404 || response.status() === 204) return
  const body = await response.text()
  if (body) return JSON.parse(body)
}

const noteRow = n => [n.id, n.content, n.note_type]
const shown = notes => notes.map(([id, title]) => [id, title])
async function create(kind, title) {
  const n = await call('POST', '/api/notes', { project_id: project, note_type: kind, content: title })
  assert.match(n.id, /^[a-f0-9-]{36}$/)
  assert(!ledger.has(n.id))
  assert.deepEqual(noteRow(n), [n.id, title, kind])
  ledger.set(n.id, noteRow(n))
  return n.id
}
async function change(id, title) {
  const at = '/api/notes/' + id
  await call('PATCH', at, { content: title })
  const note = await call('GET', at)
  assert.deepEqual(noteRow(note), [id, title, ledger.get(id)[2]])
  ledger.set(id, noteRow(note))
  return id
}
async function remove(id) {
  const at = '/api/notes/' + id
  await call('DELETE', at)
  await call('GET', at, undefined, 404)
  assert(ledger.delete(id))
  return id
}

async function seed() {
  project = (await call('POST', '/api/projects', { name: 'Overflow', slug: 'overflow', profile: 'work' })).id
  assert.match(project, /^[a-f0-9-]{36}$/)
  const workspace = '/api/workspaces/' + slug
  await call('POST', '/api/workspaces', { name: 'Convergence', slug })
  await call('POST', workspace + '/projects', { project_id: project })
  assert.deepEqual((await call('GET', workspace + '/projects')).map(p => p.id), [project])
  assert.equal((await snapshot(null)).total, 0)
  for (let first = 0; first < 109; first += 8) {
    await Promise.all(Array.from({ length: Math.min(8, 109 - first) }, (_, i) =>
      create(kinds[(first + i) % 2], 'Seed note ' + (first + i))))
  }
}

// The independent writer reads in pages of 50. The UI may combine requests
// when rereading an already expanded prefix, up to 100 records per request.
async function snapshot(kind) {
  const rows = []
  let total, revision
  do {
    const offset = rows.length
    const params = new URLSearchParams({ workspace_slug: slug, snapshot: 'true', offset, limit: 50 })
    if (kind) params.set('note_type', kind)
    const page = await call('GET', '/api/notes?' + params)
    assert.equal(page.offset, offset)
    assert(typeof page.revision === 'string' && page.revision.trim())
    if (!offset) ({ total, revision } = page)
    assert.equal(page.revision, revision, 'writer mixed revisions')
    assert.equal(page.total, total, 'writer mixed totals')
    assert.equal(page.items.length, Math.min(50, total - offset))
    rows.push(...page.items.map(noteRow))
  } while (rows.length < total)
  const expected = [...ledger.values()].filter(row => !kind || row[2] === kind)
  assert.equal(total, expected.length)
  assert.equal(new Set(rows.map(r => r[0])).size, total)
  for (const row of rows) assert.deepEqual(row, ledger.get(row[0]), 'writer differs from confirmed operations')
  if (kind) assert(rows.every(row => row[2] === kind))
  return { rows, total, revision }
}

function listen(view, socket) {
  const url = new URL(socket.url())
  if (url.pathname !== '/ws/events') return
  view.connections++
  if (url.searchParams.get('continuity') !== '1' || url.searchParams.has('entity_types') ||
      url.searchParams.has('project_id')) view.errors.push('unexpected subscription')
  socket.on('close', () => view.errors.push('event socket closed'))
  socket.on('socketerror', () => view.errors.push('event socket error'))
  socket.on('framereceived', ({ payload }) => {
    let frame
    try { frame = JSON.parse(String(payload)) } catch { return }
    if (frame.type === 'auth_ok') {
      view.auth++
      if (!frame.features?.includes('continuity_v1')) view.errors.push('missing continuity capability')
    } else if (frame.kind === 'checkpoint') {
      if (frame.stream_seq !== String(view.last)) view.errors.push('bad checkpoint')
    } else if (frame.entity_type || frame.kind === 'missed') {
      if (frame.stream_seq !== String(++view.last)) view.errors.push('nonconsecutive stream_seq')
      if (frame.entity_type === 'note') view.notes++
      if (frame.kind === 'missed') {
        view.losses.push({ count: frame.count, stream_seq: frame.stream_seq, at: performance.now() })
      }
      if (frame.entity_type === 'plan' && /^other-\d+-\d+$/.test(frame.entity_id))
        view.plans.push(frame.entity_id)
    }
  })
}

function observe(page, kind) {
  const view = { page, kind, errors: [], connections: 0, auth: 0, documents: 0,
    notes: 0, last: 0, plans: [], losses: [], gets: [], pending: new Set() }
  page.on('websocket', socket => listen(view, socket))
  page.on('pageerror', () => view.errors.push('page error'))
  page.on('request', r => {
    const url = new URL(r.url())
    if (r.resourceType() === 'document') view.documents++
    if (r.resourceType() === 'script' && !url.pathname.startsWith('/next/')) view.errors.push('legacy script')
    if (url.pathname !== '/api/notes' || r.method() !== 'GET') return
    const params = url.searchParams
    if (url.origin !== ui || params.get('snapshot') !== 'true' || params.get('workspace_slug') !== slug ||
        params.get('note_type') !== kind) view.errors.push('unexpected notes request scope')
    view.pending.add(r)
    view.gets.push({ request: r, losses: view.losses.length,
      offset: Number(params.get('offset')), limit: Number(params.get('limit')) })
  })
  for (const event of ['requestfailed', 'requestfinished']) page.on(event, r => view.pending.delete(r))
  return view
}

function intact(v) {
  assert.deepEqual(v.errors, [], 'invalid browser or socket state')
  assert.equal(v.documents, 1, 'unexpected page reload')
  assert.equal(v.connections, 1, 'unexpected event socket reconnect')
  assert.equal(v.auth, 1, 'unexpected event socket reauthentication')
  assert.equal(v.notes, 0, 'a note event reached the client')
}

async function dom(v) {
  return v.page.locator('.po-rows > li .po-row-link').evaluateAll(anchors => {
    const rows = []
    for (const a of anchors) {
      const match = a.pathname.match(/\/notes\/([0-9a-f-]{36})$/i)
      if (match) rows.push([match[1], a.textContent.trim()])
    }
    const total = Number(document.querySelector('.po-page-count')?.textContent.trim())
    return { rows, total }
  })
}
async function match(v, reference, depth, wave) {
  const until = Date.now() + 60000
  const expected = { rows: shown(reference.rows.slice(0, depth)), total: reference.total }
  do {
    const actual = await dom(v)
    if (v.auth) intact(v)
    const drained = !wave || v.plans.includes('other-' + wave + '-1499')
    if (drained && v.auth && !v.pending.size && actual.rows.length >= depth && actual.total === reference.total) {
      // The More button also prefetches on intersection. A click may have
      // already loaded the next 50 while Playwright scrolled it into view.
      if (!wave) {
        assert.deepEqual(actual.rows, shown(reference.rows.slice(0, actual.rows.length)))
        return actual.rows.length
      }
      if (JSON.stringify(actual) === JSON.stringify(expected)) return actual.rows.length
    }
    await delay(120)
  } while (Date.now() < until)
  const actual = await dom(v)
  const i = actual.rows.findIndex((r, i) => r[0] !== expected.rows[i]?.[0] || r[1] !== expected.rows[i]?.[1])
  throw new Error((v.kind || 'all') + ' incomplete: ' + JSON.stringify({
    rows: actual.rows.length, total: actual.total, depth, firstDifferent: i, auth: v.auth, pending: v.pending.size,
    losses: v.losses.length, plans: v.plans.length, gets: v.gets.length
  }))
}

async function open(context, kind) {
  const reference = await snapshot(kind)
  assert.equal(reference.total, kind ? 55 : 109)
  const v = observe(await context.newPage(), kind)
  await v.page.goto(path + (kind ? '?type=' + kind : ''))
  assert.equal(new URL(v.page.url()).pathname, path)
  let depth = await match(v, reference, 50, 0)
  while (depth < reference.total) {
    try {
      await v.page.locator('.po-more').click({ timeout: 3000 })
    } catch (error) {
      // IntersectionObserver can finish the last page and remove the
      // button between scrolling and clicking. Still require real progress.
      if (error.name !== 'TimeoutError') throw error
    }
    depth = await match(v, reference, Math.min(depth + 50, reference.total), 0)
  }
  assert(v.gets.some(r => r.offset === 0 && r.limit === 50))
  assert.equal(v.losses.length, 0)
  intact(v)
  v.before = reference
  return v
}

// Verify the actual HTTP pages that started after the overflow marker.
// Comparing only the DOM could hide a refresh from a pre-loss request.
async function recovered(v, wave, after) {
  await match(v, after, after.total, wave)
  intact(v)
  assert.equal(v.losses.length, wave, 'expected one native loss per wave')
  const loss = v.losses[wave - 1]
  assert(Number.isSafeInteger(loss.count) && loss.count >= 476)
  assert(BigInt(loss.stream_seq) > BigInt(v.start.sequence))
  const plans = v.plans.slice(v.start.plans)
  assert(plans.every(id => id.startsWith('other-' + wave + '-')))
  assert.equal(new Set(plans).size, plans.length)
  assert(plans.length + loss.count >= 1500, 'unaccounted plan frames')
  const gets = v.gets.slice(v.start.gets)
  assert(gets.length, 'missing recovery GET')
  let cursor = 0
  for (const { request, losses, offset, limit } of gets) {
    assert.equal(losses, wave, 'GET began before missed')
    assert(limit > 0 && limit <= 100)
    assert.equal(offset, cursor)
    const response = await request.response()
    assert(response?.ok(), 'failed recovery GET')
    const page = await response.json()
    assert.equal(page.revision, after.revision, 'inconsistent browser revision')
    assert.equal(page.offset, offset)
    assert.equal(page.total, after.total)
    assert.deepEqual(page.items.map(noteRow), after.rows.slice(offset, offset + limit))
    cursor += page.items.length
  }
  assert.equal(cursor, after.total, 'incomplete recovery scan')
  assert.notEqual(after.revision, v.before.revision)
  v.before = after
  return { filter: v.kind || 'all', missed: loss.count, stream_seq: loss.stream_seq,
    last_seq: String(v.last), planFrames: plans.length, noteFrames: v.notes,
    windows: gets.map(({ offset, limit }) => ({ offset, limit })),
    total: after.total, revision: after.revision, recoveryMs: Math.round(performance.now() - loss.at) }
}

async function round(views, targets, wave) {
  step = 'pause ' + wave
  for (const v of views) {
    intact(v)
    assert.equal(v.pending.size, 0)
    v.start = { gets: v.gets.length, plans: v.plans.length, sequence: v.last }
  }
  await exchange('pause ' + wave, 'paused ' + wave)
  step = 'concurrent writes ' + wave
  const ids = await Promise.all(kinds.flatMap((kind, i) => [
    create(kind, 'Created ' + kind + ' wave ' + wave),
    change(targets[i].pop(), 'Updated ' + kind + ' wave ' + wave),
    remove(targets[i].shift())
  ]))
  assert.equal(new Set(ids).size, 6)
  const after = await Promise.all(views.map(v => snapshot(v.kind)))
  for (const v of views) {
    assert.deepEqual(await dom(v), { rows: shown(v.before.rows), total: v.before.total }, 'DOM changed while paused')
    intact(v)
    assert.equal(v.gets.length, v.start.gets)
    assert.equal(v.losses.length, wave - 1)
  }
  step = 'resume ' + wave
  await exchange('resume ' + wave + ' ' + JSON.stringify(ids), 'resumed ' + wave)
  step = 'recovery ' + wave
  const readings = await Promise.all(views.map((v, i) => recovered(v, wave, after[i])))
  return { wave, writes: ids.length, views: readings }
}

async function qualify() {
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  for (const origin of [ui, writer]) assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert.notEqual(ui, writer)
  const browser = await chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM })
  try {
    const context = await browser.newContext({ baseURL: ui, locale: 'en-US' })
    context.setDefaultTimeout(45000)
    const data = { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }
    assert(data.email && data.password, 'missing isolated credentials')
    const login = await context.request.post('/auth/login', { data, maxRedirects: 0 })
    assert(login.ok(), 'isolated login failed')
    const { token } = await login.json()
    assert(token)
    api = await request.newContext({ baseURL: writer, extraHTTPHeaders: { Authorization: 'Bearer ' + token } })
    step = 'seed'
    await seed()
    step = 'initial pagination'
    // The tabs share a rotating refresh cookie. Let the first login finish
    // before the next page asks to rotate it again.
    const views = [await open(context, null), await open(context, 'tip')]
    const initial = views.map(v => ({ filter: v.kind || 'all', total: v.before.total, revision: v.before.revision }))
    const targets = kinds.map(kind => views[0].before.rows.filter(row => row[2] === kind).map(row => row[0]))
    const rounds = []
    for (let wave = 1; wave <= 3; wave++) rounds.push(await round(views, targets, wave))
    for (const v of views) intact(v)
    return { client: 'leptos', initial, rounds }
  } finally {
    await api?.dispose()
    await browser.close()
  }
}

qualify().then(result => process.stdout.write('result ' + JSON.stringify(result) + '\n')).catch(e => {
  // Avoid logging credentials, socket URLs, HTTP response bodies or stdin.
  const reason = e instanceof assert.AssertionError || e.constructor === Error ? e.message.split('\n')[0] : e.name
  console.error('server-lag: ' + step + ': ' + reason.slice(0, 240))
  process.exitCode = 1
}).finally(() => {
  input.close()
  process.stdin.destroy()
})
