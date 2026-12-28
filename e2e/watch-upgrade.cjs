'use strict'
// python3 e2e/launch.py --leptos-only node e2e/watch-upgrade.cjs
// #1 and #2. The only test writes outside the browser replace the contents
// of one new Rust file under the launcher's disposable software project.
const assert = require('node:assert/strict')
const { realpath, writeFile } = require('node:fs/promises')
const { join, basename } = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const project_id = env.PO_TEST_PROJECT, slug = 'ws-proof'
const root = join(env.TMPDIR, 'project'), file = join(root, 'watch-upgrade.rs')
const workspace = encodeURIComponent(env.PO_TEST_WORKSPACE)
const route = '/workspace/' + workspace
const watch = '/api/watch', project = '/api/projects/' + slug, sync = project + '/sync'
const directory = '/api/sync'
const writes = [], errors = [], observed = []
const pathOf = r => new URL(r.url()).pathname
const symbols = ['manualfixture', 'observedchange', 'restoredwatcher', 'afterstop']
const change = n => writeFile(file, 'pub fn ' + symbols[n] + '() -> u32 { 42 }\n', { flag: n ? 'w' : 'wx' })

async function until(label, read, ready) {
  const end = Date.now() + 60000
  let value
  do {
    value = await read()
    if (ready(value)) return value
    await delay(350)
  } while (Date.now() < end)
  assert.fail(label + ' timed out: ' + JSON.stringify(value).slice(0, 500))
}

async function session(browser, phase) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  async function get(path) {
    const response = await context.request.get(path, { headers, maxRedirects: 0 })
    assert(response.ok(), path + ' gave ' + response.status())
    return response.json()
  }
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    const path = pathOf(r)
    if (r.resourceType() === 'script' && !path.startsWith('/next/')) errors.push(path)
    if ([watch, sync, directory].includes(path) && r.method() !== 'GET') writes.push(r.method() + ' ' + path)
  })
  async function press(locator, method, path) {
    const pending = page.waitForResponse(r => r.request().method() === method && pathOf(r) === path, { timeout: 90000 })
    await locator.click()
    const result = await pending
    assert(result.ok(), method + ' ' + path + ' gave ' + result.status())
    return result
  }
  const details = await until('initial indexing', () => get(project), p => p.last_synced)
  assert.equal(details.id, project_id)
  assert.equal(details.root_path, root)
  assert.equal(details.file_count, phase ? 1 : 0)
  const expected = on => ({
    running: on, watched_paths: on ? [root] : [],
    watched_projects: on ? [{ project_id, slug, path: root }] : []
  })
  const toggle = checked => page.locator('.po-thing-does').getByRole('switch', { checked })
  async function open(on) {
    await page.goto(route + '/projects/' + slug)
    assert.equal(pathOf(page), '/next' + route + '/projects/' + slug)
    await toggle(on).waitFor()
    assert.deepEqual(await get(watch), expected(on))
  }
  async function setWatch(on) {
    const result = await press(toggle(!on), on ? 'POST' : 'DELETE', watch)
    if (on) assert.deepEqual(result.request().postDataJSON(), { project_id, path: null })
    else assert.deepEqual([...new URL(result.url()).searchParams], [['project_id', project_id]])
    assert.deepEqual(await result.json(), expected(on))
    await toggle(on).waitFor()
    assert.deepEqual(await get(watch), expected(on))
  }
  async function manual(command = sync) {
    if (command === directory) {
      await page.goto('/next' + route + '/admin')
      assert.equal(pathOf(page), '/next' + route + '/admin')
    }
    const result = await press(page.getByRole('button', { name: 'Sync', exact: true }), 'POST', command)
    if (command === directory)
      assert.deepEqual(result.request().postDataJSON(), { project_id, path: '' })
    const data = await result.json()
    if (result.status() === 202) assert.equal(data.status, 'running')
    else {
      assert(!data.skipped_reason)
      assert.equal(data.errors, 0)
      assert.equal(data.files_synced, 1)
    }
  }
  async function documents(symbol) {
    const list = await get('/api/code/search?workspace_slug=' + workspace + '&q=' + symbol)
    return list.hits.map(hit => hit.document)
  }
  async function indexed(n) {
    const symbol = symbols[n]
    const hits = await until(symbol, () => documents(symbol), docs => docs.some(doc => doc.symbols.includes(symbol)))
    assert.equal(hits.length, 1)
    const doc = hits[0]
    assert.equal(doc.path, file)
    assert.equal(doc.project_id, project_id)
    assert.equal(doc.project_slug, slug)
    assert.deepEqual(doc.symbols, [symbol])
    assert.equal((await get(project)).file_count, 1)
    await page.goto(route + '/code?q=' + symbol)
    assert.equal(pathOf(page), '/next' + route + '/code')
    const row = page.locator('.po-row').filter({ has: page.getByText(file, { exact: true }) })
    await row.locator('code').filter({ hasText: symbol }).waitFor()
    assert.equal(await row.count(), 1)
    observed.push(symbol)
  }
  await open(phase < 2)
  if (phase === 0) {
    // Creation auto-registers the project. Disable that watcher before
    // introducing the first source, so only Sync can make it searchable.
    await setWatch(false)
    await change(0)
    await manual(directory)
    await indexed(0)
    await open(false)
    await setWatch(true)
    await change(1)
    await indexed(1)
  } else if (phase === 1) {
    await indexed(1)
    // This edit is after the actual server restart, with no POST /watch.
    await change(2)
    await indexed(2)
    await open(true)
    await setWatch(false)
  } else {
    await indexed(2)
    await change(3)
    // Check over two complete 3 s debounce windows. While disabled the
    // index must still hold the previous symbol, not the current file.
    const end = Date.now() + 7000
    do {
      await delay(500)
      const docs = await documents(symbols[2])
      assert.deepEqual(docs.map(doc => doc.symbols), [[symbols[2]]])
    } while (Date.now() < end)
    await open(false)
    await manual()
    await indexed(3)
    assert.deepEqual(await get(watch), expected(false))
  }
  await context.close()
  assert.deepEqual(errors, [])
}

async function qualify(browser) {
  assert.equal(await realpath(root), root)
  for (let phase = 0; phase <= 2; phase++) {
    if (phase) await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    await session(browser, phase)
  }
  assert.deepEqual(writes, ['DELETE ' + watch, 'POST ' + directory, 'POST ' + watch, 'DELETE ' + watch, 'POST ' + sync])
  console.log(JSON.stringify({ client: 'leptos', project_id, observed, writes, restarts: 2 }))
}

assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
assert(basename(env.TMPDIR).startsWith('po-ws-'))
require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
