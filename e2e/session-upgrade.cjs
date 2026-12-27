'use strict'
// PO_TEST_CHAT=1 python3 e2e/launch.py --leptos-only node e2e/session-upgrade.cjs
// #18–19. No browser interception. Only the two OpenAI-compatible endpoints
// are fixtures. The target checks that it really received the earlier exchange.
const assert = require('node:assert/strict')
const { spawn, execFile } = require('node:child_process')
const { once } = require('node:events')
const { readFileSync } = require('node:fs')
const { basename, join } = require('node:path')
const { createInterface } = require('node:readline')
const { setTimeout: delay } = require('node:timers/promises')
const restart = require('node:util').promisify(execFile)
const { chromium } = require('playwright')
const { env } = process
const baseURL = env.PO_TEST_URL, workspace = env.PO_TEST_WORKSPACE
const sessions = '/api/chat/sessions', providers = '/api/chat/providers'
const activity = '/next/workspace/convergence/activity'
const title = 'Local provider transfer'
const prompts = ['Session fixture first exchange', 'Session fixture continue on the second provider']
const answers = [env.PO_TEST_CHAT_ANSWER, 'The second local model received the earlier exchange.']
const models = ['essai', 'essai2'].map(id => ({ provider: id, model: id }))
const roles = { pilot: models[0] }
const writes = [], errors = [], observed = []
const pathOf = r => new URL(r.url()).pathname
const compact = s => s.replace(/\s+/gu, '')

function isolated() {
  for (const key of ['PO_TEST_CHAT', 'PO_ISOLATED_OBRAIN', 'PO_LEPTOS_ONLY']) assert.equal(env[key], '1', key)
  for (const url of [baseURL, env.PO_TEST_CHAT_ORIGIN]) assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert(answers[0] && answers[0] !== answers[1])
  assert.equal(workspace, 'convergence')
  assert(basename(env.TMPDIR).startsWith('po-ws-'))
  assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
  assert(readFileSync(env.PO_TEST_RESTART).equals(readFileSync(join(__dirname, 'launch.py'))))
}

// Reuse the launcher's Python fixture, with a different origin, model and
// answer. Only boolean evidence leaves the server, never the received prompt.
const targetScript = String.raw`
import json, sys, threading
from http.server import ThreadingHTTPServer
import modele_d_essai as model
first, reply, follow, model.REPONSE = sys.argv[1:]
model.MODELE = 'essai2'
tool, turn = model.outil, model.tour
def required(request):
    if isinstance(request.get("tool_choice"), dict) or len(request.get("tools") or []) == 1:
        return tool(request)
    return None, None
def checked(request):
    messages = json.dumps(request.get("messages", []), ensure_ascii=False)
    if follow in messages:
        print(json.dumps(dict(model=request.get('model') == model.MODELE,
            previous=first in messages, answer=reply[:20] in messages and reply[-20:] in messages,
            relay='<conversation_relay' in messages, once=messages.count(follow) == 1)))
    return turn(request)
model.outil, model.tour = required, checked
class Target(model.Service):
    def do_POST(self):
        if self.headers.get("authorization") or self.headers.get("x-api-key"):
            print(json.dumps({"unexpectedCredential": True}))
            self.send_error(400)
            return
        super().do_POST()
with ThreadingHTTPServer(('127.0.0.1', 0), Target) as server:
    print('http://127.0.0.1:' + str(server.server_port))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        sys.stdin.buffer.read(1)
    finally:
        server.shutdown()
        worker.join()
`

async function withTarget(run) {
  const child = spawn('python3', ['-B', '-u', '-c', targetScript, prompts[0], answers[0], prompts[1], answers[1]], {
    cwd: join(__dirname, '..', 'tests', 'parite'), stdio: ['pipe', 'pipe', 'inherit']
  })
  const feed = createInterface({ input: child.stdout })
  const closed = once(child, 'close')
  try {
    const [origin] = await Promise.race([
      once(feed, 'line', { signal: AbortSignal.timeout(60000) }),
      closed.then(() => { throw Error('Second local provider stopped before serving') })
    ])
    assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/)
    assert.notEqual(origin, env.PO_TEST_CHAT_ORIGIN)
    feed.on('line', line => observed.push(JSON.parse(line)))
    await run([env.PO_TEST_CHAT_ORIGIN, origin])
  } finally {
    child.stdin.end()
    const stop = setTimeout(() => child.kill('SIGKILL'), 5000)
    try { assert.equal((await closed)[0], 0) } finally { clearTimeout(stop) }
  }
}

async function open(browser, origins, seed) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const auth = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(auth.ok())
  const headers = { Authorization: 'Bearer ' + (await auth.json()).token }
  async function api(path, method = 'GET', data) {
    const response = await context.request.fetch(path, { method, headers, data, timeout: 90000, maxRedirects: 0 })
    assert(response.ok(), method + ' ' + path + ' gave ' + response.status())
    if (response.status() !== 204) return response.json()
  }
  const project = await api('/api/projects/ws-proof')
  assert.equal(project.id, env.PO_TEST_PROJECT)
  assert.equal(project.root_path, join(env.TMPDIR, 'project'))
  if (seed) {
    assert.equal((await api(sessions + '?workspace_slug=' + workspace)).total, 0)
    for (const [i, { provider: id, model }] of models.entries()) {
      const origin = origins[i]
      await api(providers, 'POST', { id, label: id, kind: 'openai_compatible', base_url: origin + '/v1',
        default_model: model, cost_source: 'unknown', credential_ref: 'none', context_window: 200000 })
      for (const path of ['/api/chat/llm-consents', '/api/projects/ws-proof/llm-consent']) {
        assert.equal((await api(path, 'PUT', { provider_id: id, origin })).valid, true)
      }
    }
    await api('/api/chat/roles', 'PUT', roles)
    await api('/api/chat/auto-models', 'PUT', { models })
  }
  async function verifyDefaults() {
    const listing = await api(providers)
    assert.equal(listing.default_provider, 'essai')
    for (const [i, choice] of models.entries()) {
      const provider = listing.providers.find(p => p.id === choice.provider)
      assert(provider.allowed_for_project && provider.endpoint_origin === origins[i])
      assert(provider.models.some(m => m.id === choice.model))
    }
    assert.deepEqual(await api('/api/chat/roles'), roles)
    assert.deepEqual(await api('/api/chat/auto-models'), { models, all_available: false })
  }
  await verifyDefaults()
  const page = await context.newPage()
  page.setDefaultTimeout(90000)
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    const url = new URL(r.url())
    if (url.origin !== baseURL || (r.resourceType() === 'script' && !url.pathname.startsWith('/next/')))
      errors.push('unexpected origin or script')
    if (url.pathname.startsWith('/api/') && r.method() !== 'GET') writes.push(r.method() + ' ' + url.pathname)
  })
  await page.goto(activity)
  return { context, page, api, verifyDefaults }
}

const chatRow = (page, id) => page.locator('.po-content .po-chats-one[data-chat-session="' + id + '"]')
const inPanel = (url, id) => url.pathname === activity &&
  url.searchParams.get('chat') === id && url.searchParams.get('chatView') === 'open'
const panelTitle = page => page.locator('.po-chat-one').getByRole('heading', { name: title, exact: true, level: 2 })

async function create(page) {
  await page.getByText('No conversations in this workspace', { exact: true }).waitFor()
  await page.locator('.po-chat-toggle').click()
  await page.locator('.po-scope select').waitFor()
  const form = page.locator('[data-chat-compose="new"]')
  await form.locator('textarea').fill(prompts[0])
  const sent = page.waitForResponse(r => r.request().method() === 'POST' && pathOf(r) === sessions)
  await form.locator('button[type=submit]').click()
  const response = await sent
  assert.deepEqual(response.request().postDataJSON(), {
    workspace_slug: workspace, cwd: join(env.TMPDIR, 'project'), message: prompts[0]
  })
  assert(response.ok())
  const { session_id: id } = await response.json()
  assert.match(id, /^[0-9a-f-]{36}$/)
  await page.waitForURL(url => inPanel(url, id))
  return id
}

async function transcript(api, id, handoff) {
  const deadline = Date.now() + 90000, turns = handoff ? 2 : 1
  do {
    const result = await api(sessions + '/' + id + '/messages?offset=0&limit=1000')
    const events = result.messages
    assert.equal(events.length, result.total_count)
    assert.equal(result.offset, 0)
    assert(events.every((e, i) => Number.isSafeInteger(e.seq) && (!i || e.seq > events[i - 1].seq)),
      'stored session events must be ordered and unique')
    const done = events.filter(e => e.type === 'result' && !e.parent_tool_use_id)
    assert(!done.some(e => e.is_error), 'chat provider failed')
    const switched = events.filter(e => e.type === 'provider_switched')
    if (done.length < turns || switched.length < turns - 1) {
      await delay(250)
      continue
    }
    assert.equal(done.length, turns)
    assert.equal(switched.length, turns - 1)
    if (handoff) {
      const event = switched[0]
      assert.equal(event.session_id, id)
      assert.equal(event.from_provider, 'essai')
      assert.equal(event.to_provider, 'essai2')
      assert.equal(event.model, 'essai2')
      assert.equal(event.relayed_entries, handoff.relayed_entries)
      assert.equal(event.omitted_entries, 0)
    }
    const spoken = events.filter(e => e.type === 'user_message' ||
      (e.type === 'assistant_text' && e.parent_tool_use_id == null))
    const users = spoken.filter(e => e.type === 'user_message')
    assert.equal(users.length, turns)
    assert.equal(new Set(spoken.map(e => e.id)).size, spoken.length)
    for (const [i, user] of users.entries()) {
      assert.equal(user.content, prompts[i], 'only the typed message belongs in the shared thread')
      const parts = spoken.filter(e => e.type === 'assistant_text' && e.seq > user.seq &&
        (!users[i + 1] || e.seq < users[i + 1].seq))
      assert(parts.length && parts.at(-1).seq < done[i].seq)
      if (i) assert(done[i - 1].seq < user.seq)
      assert.equal(compact(parts.map(e => e.content).join('')), compact(answers[i]))
    }
    return spoken.map(({ id, seq, type, content }) => ({ id, seq, type, content }))
  } while (Date.now() < deadline)
  assert.fail('conversation did not finish in time')
}

async function visible(page, spoken) {
  // A turn may group multiple stored fragments. Live turn keys can be
  // temporary, so compare event ranks on REST and ordered voices in the DOM.
  const turns = []
  for (const event of spoken) {
    const voice = event.type === 'user_message' ? 'person' : 'assistant'
    if (voice === 'assistant' && turns.at(-1)?.voice === voice) {
      turns.at(-1).text += compact(event.content)
    } else {
      turns.push({ voice, text: compact(event.content) })
    }
  }
  await page.waitForFunction(expected => {
    if (document.querySelector('.po-works, .po-talk-state')) return false
    const actual = [...document.querySelectorAll('li[data-chat-voice]')].map(turn => ({
      voice: turn.dataset.chatVoice,
      text: [...turn.querySelectorAll(':scope > .po-prose, :scope > .po-bubble > .po-prose')].map(p => p.textContent).join('').replace(/\s+/gu, '')
    }))
    return JSON.stringify(actual) === JSON.stringify(expected)
  }, turns, { timeout: 90000 })
}

function identity(record, before, model, route, by) {
  for (const key of ['id', 'project_slug', 'workspace_slug', 'conversation_id', 'title'])
    assert.equal(record[key] ?? null, before[key] ?? null, key)
  assert.equal(record.model, model)
  assert.equal(record.provider_id, model)
  assert.equal(record.routing_mode, route)
  assert.equal(record.routed_by, by)
  assert.equal(record.routing_pool, undefined)
}

async function verify(site, before, model, route, by) {
  const listing = await site.api(sessions + '?workspace_slug=' + workspace + '&limit=50&offset=0')
  assert.equal(listing.total, 1)
  assert.equal(listing.items.length, 1)
  identity(listing.items[0], before, model, route, by)
  identity(await site.api(sessions + '/' + before.id), before, model, route, by)
  const row = chatRow(site.page, before.id)
  // Provider and model can have the same label. Check the actual model.
  const modelText = row.locator('.po-chats-facts span[title="' + model + '"] > bdi')
  await modelText.waitFor()
  assert.equal(await modelText.innerText(), model)
  assert.equal(await site.page.locator('.po-content [data-chat-session]').count(), 1)
}

async function edit(page, id, mode, target) {
  const moving = mode === 'switch'
  const method = moving ? 'POST' : 'PUT'
  const path = sessions + '/' + id + (moving ? '/switch-provider' : '/routing')
  await chatRow(page, id).locator('button[data-session-settings="' + id + '"]').click()
  const dialog = page.locator('dialog[open]'), form = dialog.locator('form#po-form')
  const select = key => form.locator('[data-session-' + key + '] select')
  const submit = dialog.locator('button[type=submit][form=po-form]')
  assert.equal(await select('mode').inputValue(), '')
  await select('mode').selectOption(mode)
  if (moving) {
    assert.equal(await select('provider').inputValue(), '')
    assert((await select('provider').locator('option[value=essai2]').textContent()).includes(target))
    await select('provider').selectOption('essai2')
  }
  if (mode !== 'auto') {
    assert.equal(await select('model').inputValue(), '')
    await select('model').selectOption(moving ? 'essai2' : 'essai')
  }
  if (moving) {
    const draft = form.locator('textarea')
    await draft.fill('Unconfirmed draft')
    const confirm = form.locator('input[type=checkbox]')
    assert(!(await confirm.isChecked()))
    await confirm.check()
    await draft.fill(prompts[1])
    assert(!(await confirm.isChecked()), 'new text needs a fresh transfer confirmation')
    const count = writes.length
    await submit.click()
    await form.getByRole('alert').waitFor()
    assert.equal(writes.length, count)
    await confirm.check()
  }
  const responses = []
  const log = r => responses.push(r)
  page.on('response', log)
  const sent = page.waitForResponse(r => r.request().method() === method && pathOf(r) === path)
  await submit.click()
  const response = await sent
  assert.equal(response.status(), 200)
  const body = response.request().postDataJSON()
  if (moving) assert.deepEqual(body, { ...models[1], message: prompts[1] })
  else assert.deepEqual({ auto: false, routing_pool: [], ...body },
    { auto: mode === 'auto', routing_pool: mode === 'auto' ? [] : [models[0]] })
  await dialog.waitFor({ state: 'hidden' })
  assert.equal(pathOf(page), activity)
  const read = r => pathOf(r) === sessions + '/' + id && r.request().method() === 'GET'
  const confirmation = responses.slice(responses.indexOf(response) + 1).find(read) ||
    await page.waitForResponse(read)
  page.off('response', log)
  assert(confirmation.ok())
  const current = await confirmation.json()
  assert.equal(current.id, id)
  assert.equal(current.provider_id, moving ? 'essai2' : 'essai')
  assert.equal(current.routing_mode, moving ? undefined : mode === 'auto' ? 'full' : 'primary')
  return response.json()
}

async function view(site, id, recorded) {
  const link = chatRow(site.page, id).locator('a.po-chats-name')
  assert.equal(await link.getAttribute('href'), '/next/workspace/' + workspace + '/chat/' + id)
  await link.click()
  await site.page.waitForURL(url => inPanel(url, id))
  await panelTitle(site.page).waitFor()
  await visible(site.page, recorded)
}

// A second login avoids sharing a rotating refresh cookie. Watch the original
// socket only, without modifying frames or ever logging the ticket.
async function observe(browser, origins, id, first) {
  const listener = await open(browser, origins, false)
  const { page } = listener
  const path = '/ws/chat/' + id
  const frames = []
  let connections = 0, closed = 0, replayed = 0
  page.on('websocket', socket => {
    if (pathOf(socket) !== path) return
    connections++
    socket.on('close', () => { closed++ })
    socket.on('framereceived', ({ payload }) => {
      let event
      try { event = JSON.parse(String(payload)) } catch { return }
      if (event.type === 'replay_complete') replayed++
      else if (replayed && ['user_message', 'assistant_text', 'result', 'provider_switched'].includes(event.type))
        frames.push(event)
    })
  })
  await view(listener, id, first)
  const deadline = Date.now() + 30000
  while (!replayed && Date.now() < deadline) await delay(50)
  assert.equal(replayed, 1, 'listener must finish replay before the transfer')
  const boot = await page.evaluate(() => performance.timeOrigin)
  const reads = []
  page.on('request', r => {
    if (r.resourceType() === 'document' || pathOf(r) === sessions + '/' + id + '/messages')
      reads.push(pathOf(r))
  })
  return async both => {
    await visible(page, both)
    await panelTitle(page).waitFor()
    assert(inPanel(new URL(page.url()), id))
    assert.equal(await page.evaluate(() => performance.timeOrigin), boot)
    assert.deepEqual(reads, [], 'listener reloaded or fetched the transcript again')
    assert.deepEqual({ connections, closed, replayed }, { connections: 1, closed: 0, replayed: 1 })
    const live = frames.filter(f => !f.parent_tool_use_id)
    assert(live.every(f => f.seq === 0 && !f.replaying))
    assert.deepEqual(live.filter(f => f.type === 'user_message').map(f => f.content), [prompts[1]])
    assert.equal(compact(live.filter(f => f.type === 'assistant_text').map(f => f.content).join('')),
      compact(answers[1]))
    assert.equal(live.filter(f => f.type === 'result' && !f.is_error).length, 1)
    // Both provider channels may announce the handoff. Its stored event must
    // be unique (checked by transcript), and both announcements name our id.
    const switches = live.filter(f => f.type === 'provider_switched')
    assert(switches.length && switches.every(f => f.session_id === id &&
      f.from_provider === 'essai' && f.to_provider === 'essai2' && f.model === 'essai2'))
    await listener.context.close()
    return { connections, announcements: switches.length, reloads: reads.length }
  }
}

async function qualify(browser, origins) {
  const site = await open(browser, origins, true)
  const { page, api } = site
  const id = await create(page)
  const first = await transcript(api, id)
  await visible(page, first)
  // The generated title need not be stable. Give this thread a known one.
  await api(sessions + '/' + id, 'PATCH', { title })
  const before = await api(sessions + '/' + id)
  assert.equal(before.id, id)
  assert.equal(before.title, title)
  assert.equal(before.workspace_slug, workspace)
  assert.equal(before.provider_id, 'essai')
  assert.equal(before.model, 'essai')
  await page.goto(activity)
  for (const [mode, route, by] of [['auto', 'full', 'auto'], ['primary', 'primary', 'request']]) {
    const changed = await edit(page, id, mode)
    identity(changed, before, 'essai', route, by)
    await verify(site, before, 'essai', route, by)
    assert.deepEqual(await transcript(api, id), first)
  }
  const continued = await observe(browser, origins, id, first)
  const handoff = await edit(page, id, 'switch', origins[1])
  assert.equal(handoff.session_id, id)
  assert.equal(handoff.previous_session_id, id)
  assert.equal(handoff.stream_url, '/ws/chat/' + id)
  assert.equal(handoff.conversation_id ?? null, before.conversation_id ?? null)
  assert(handoff.relayed_entries >= 2)
  assert.equal(handoff.omitted_entries, 0)
  const both = await transcript(api, id, handoff)
  assert.deepEqual(both.slice(0, first.length), first)
  const listener = await continued(both)
  await verify(site, before, 'essai2', undefined, 'request')
  await view(site, id, both)
  await site.verifyDefaults()
  await site.context.close()
  assert.deepEqual(observed, [{ model: true, previous: true, answer: true, relay: true, once: true }])
  await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const restored = await open(browser, origins, false)
  await verify(restored, before, 'essai2', undefined, 'request')
  assert.deepEqual(await transcript(restored.api, id, handoff), both)
  await view(restored, id, both)
  await restored.context.close()
  assert.deepEqual(writes, ['POST ' + sessions, 'PUT ' + sessions + '/' + id + '/routing',
    'PUT ' + sessions + '/' + id + '/routing', 'POST ' + sessions + '/' + id + '/switch-provider'])
  assert.deepEqual(errors, [])
  console.log(JSON.stringify({ client: 'leptos', workspace, id, writes, listener, relayed: handoff.relayed_entries,
    omitted: handoff.omitted_entries, targetSawHistory: true, ranks: both.map(e => e.seq), restarts: 1 }))
}

isolated()
withTarget(async origins => {
  const browser = await chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM })
  try { await qualify(browser, origins) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
