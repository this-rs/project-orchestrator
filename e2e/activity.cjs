// PO_TEST_CHAT=1 python3 e2e/launch.py --leptos-only node e2e/activity.cjs
// A fresh authenticated PO + Obrain, with only the language model supplied
// by tests/parite. No intercepted HTTP request or synthetic browser event.
const assert = require('node:assert/strict')
const { existsSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const { chromium } = require('playwright')

const baseURL = process.env.PO_TEST_URL
const workspace = process.env.PO_TEST_WORKSPACE
const origin = process.env.PO_TEST_CHAT_ORIGIN
const answer = process.env.PO_TEST_CHAT_ANSWER
const held = process.env.PO_TEST_CHAT_HOLD, late = process.env.PO_TEST_CHAT_LATE
for (const name of ['PO_TEST_CHAT', 'PO_ISOLATED_OBRAIN', 'PO_LEPTOS_ONLY']) {
  assert.equal(process.env[name], '1', name)
}
for (const address of [baseURL, origin]) {
  const local = new URL(address)
  assert.equal(local.hostname, '127.0.0.1')
  assert.equal(local.protocol, 'http:')
  assert(local.port && local.origin === address)
}
assert(answer && workspace && held && late && process.env.TMPDIR)
const sessions = '/api/chat/sessions'
const prefix = '/workspace/' + encodeURIComponent(workspace)
const activity = prefix + '/activity'
const local = '/next' + activity

async function checkAnchors(page, api, id, one, title) {
  const link = page.locator('a[href="' + local + '/' + id + '"]')
  // A task without prior links. Check both indexes after each editor action,
  // including the two ordered PATCHes needed to keep at least one role.
  const plan = await api('POST', '/api/plans', { title: 'Anchor plan', project_id: process.env.PO_TEST_PROJECT, description: 'fixture' })
  const task = await api('POST', '/api/plans/' + plan.id + '/tasks', { title: 'Anchor task', description: 'fixture' })
  const anchors = one + '/anchors'
  const inverse = '/api/chat/anchored-sessions?target_type=task&target_id=' + task.id
  const before = await api('GET', anchors)
  const button = name => page.getByRole('button', { name, exact: true })
  const empty = page.getByText('No conversation is anchored here yet.', { exact: true })
  const row = page.locator('.po-row').filter({ has: link })
  const writes = []
  page.on('request', r => {
    const path = new URL(r.url()).pathname
    if (path.startsWith(anchors) && r.method() !== 'GET')
      writes.push([r.method(), path, r.headers()['if-match'], r.postDataJSON()])
  })
  async function checkRole(role) {
    await row.getByText(role, { exact: true }).waitFor()
    await link.getByText(title, { exact: true }).waitFor()
    const forward = await api('GET', anchors)
    const matching = forward.anchors.filter(a => a.target_type === 'task' && a.target_id === task.id)
    assert.equal(matching.length, 1)
    const [anchor] = matching
    assert.equal(anchor.session_id, id)
    assert.deepEqual(anchor.roles, [role.toLowerCase()])
    const reverse = await api('GET', inverse)
    assert.deepEqual(reverse.items.map(it => [it.session.id, it.anchor]), [[id, anchor]])
    return anchors + '/' + anchor.id
  }
  await page.goto('/next' + prefix + '/tasks/' + task.id)
  await empty.waitFor()
  await button('Link conversation').click()
  await page.locator('.po-row').filter({ hasText: title }).getByRole('button', { name: 'Choose' }).click()
  await button('Link as focus').click()
  const anchorPath = await checkRole('Focus')
  await button('Manage link').click()
  await button('Change to mention').click()
  assert.equal(await checkRole('Mention'), anchorPath)
  await button('Manage link').click()
  await button('Unlink').click()
  await page.locator('button.vw-bouton--danger').filter({ hasText: 'Unlink' }).click()
  await empty.waitFor()
  assert.equal(await link.count(), 0)
  const after = await api('GET', anchors)
  assert.deepEqual(after.anchors, before.anchors)
  assert.deepEqual((await api('GET', inverse)).items, [])
  const etag = n => '"' + (before.version + n) + '"'
  assert.equal(after.version, before.version + 4)
  assert.deepEqual(writes, [
    ['POST', anchors, etag(0), { target_type: 'task', target_id: task.id, roles: ['focus'] }],
    ['PATCH', anchorPath, etag(1), { action: 'promote', role: 'mention' }],
    ['PATCH', anchorPath, etag(2), { action: 'demote', role: 'focus' }],
    ['DELETE', anchorPath, etag(3), null],
  ])
  return writes
}

function interrupted({ messages, total_count }, ranks) {
  assert.equal(messages.length, total_count)
  assert(!JSON.stringify(messages).includes(late), 'late response persisted')
  const ends = messages.filter(e => e.type === 'result' && !e.parent_tool_use_id)
  if (ends.length < 3) return null
  assert.equal(ends.length, 3)
  const last = ends[2]
  assert.equal(last.stop_reason, 'interrupted')
  assert.equal(last.subtype, 'interrupted')
  assert.equal(last.is_error, false)
  const spoken = messages.filter(e => e.type === 'user_message' ||
    (e.type === 'assistant_text' && e.parent_tool_use_id == null))
  const user = spoken.pop()
  assert.equal(user.type, 'user_message')
  assert(user.content.includes(held))
  assert(ends[1].seq < user.seq && user.seq < last.seq)
  assert.deepEqual(spoken.map(e => e.seq), ranks, 'earlier transcript changed')
  assert(user.id && last.id)
  return { message: user.id, result: last.id, seq: last.seq, reason: last.stop_reason }
}

async function qualify(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const errors = [], scripts = new Set()
  context.on('page', tab => tab.on('pageerror', error => errors.push(error.message)))
  context.on('request', request => {
    const path = new URL(request.url()).pathname
    if (request.resourceType() === 'script' || path.includes('/assets/')) scripts.add(path)
  })
  const page = await context.newPage()
  const byHeading = (tab, text) => tab.getByRole('heading', { name: text, exact: true })
  const response = (method, path) => page.waitForResponse(
    r => r.request().method() === method && new URL(r.url()).pathname === path,
    { timeout: 90000 })

  await page.goto(activity)
  assert.equal(new URL(page.url()).pathname, local)
  await page.locator('input[type=email]').fill(process.env.PO_TEST_EMAIL)
  await page.locator('input[type=password]').fill(process.env.PO_TEST_PASSWORD)
  const login = response('POST', '/auth/login')
  // The list, and not what its filters are made of.
  const listing = page.waitForResponse(r => {
    const url = new URL(r.url())
    return r.request().method() === 'GET' && url.pathname === sessions && url.searchParams.get('offset') === '0'
  }, { timeout: 90000 })
  await page.locator('button[type=submit]').click()
  const auth = await login
  assert(auth.ok(), 'password login failed')
  const headers = { Authorization: 'Bearer ' + (await auth.json()).token }
  const first = await listing
  assert(first.ok())
  const query = new URL(first.url()).searchParams
  assert.equal(query.get('workspace_slug'), workspace)
  assert.equal(query.get('offset'), '0')
  assert.equal(query.get('limit'), '30')
  assert.equal((await first.json()).total, 0)
  await page.getByText('No conversations in this workspace', { exact: true }).waitFor()

  async function api(method, path, data) {
    const res = await context.request.fetch(path, { method, headers, data, timeout: 90000 })
    if (!res.ok()) assert.fail(method + ' ' + path + ' returned ' + res.status() + ' ' + (await res.text()).slice(0, 250))
    if (res.status() !== 204) return res.json()
  }
  // Pin the pilot and verify the binding before submitting any message.
  const pilot = { provider: 'essai', model: 'essai' }
  await api('POST', '/api/chat/providers', {
    id: 'essai', kind: 'openai_compatible', label: 'Essai', base_url: origin + '/v1',
    default_model: 'essai', cost_source: 'unknown', credential_ref: 'none', context_window: 200000,
  })
  const consent = { provider_id: 'essai', origin }
  assert.equal((await api('PUT', '/api/chat/llm-consents', consent)).valid, true)
  assert.equal((await api('PUT', '/api/projects/ws-proof/llm-consent', consent)).valid, true)
  await api('PUT', '/api/chat/roles', { pilot })
  const providers = await api('GET', '/api/chat/providers')
  assert.equal(providers.default_provider, 'essai')
  const provider = providers.providers.find(p => p.id === 'essai')
  assert(provider.allowed_for_project && provider.endpoint_origin === origin)

  async function submit(kind, text, path, body) {
    const form = page.locator('[data-chat-compose="' + kind + '"]')
    const send = form.locator('button[type=submit]')
    assert(await send.isDisabled(), 'empty draft must not submit')
    await form.locator('textarea').fill(text)
    const result = response('POST', path)
    await send.click()
    const res = await result
    const sent = res.request().postDataJSON()
    for (const [name, value] of Object.entries(body)) assert.deepEqual(sent[name], value, name)
    if (!res.ok()) assert.fail(path + ' returned ' + res.status() + ' ' + (await res.text()).slice(0, 250))
    return res.json()
  }

  const prompts = ['Activity first turn', 'Activity second turn']
  await page.locator('.po-chat-toggle').click()
  await page.locator('.po-scope select').waitFor()
  const opened = await submit('new', prompts[0], sessions, {
    workspace_slug: workspace, cwd: join(process.env.TMPDIR, 'project'), message: prompts[0]
  })
  const id = opened.session_id
  assert.match(id, /^[0-9a-f-]{36}$/)
  const one = sessions + '/' + id, path = one + '/messages'
  // The chat is over the page, that does not move: the address says which conversation is there.
  await page.waitForURL(url => url.searchParams.get('chat') === id && url.searchParams.get('chatView') === 'open')
  assert.equal(new URL(page.url()).pathname, local)
  const session = await api('GET', one)
  assert.equal(session.id, id)
  assert.equal(session.workspace_slug, workspace)
  assert.equal(session.provider_id, 'essai')

  // Compare the visible transcript to the committed events. A successful
  // POST alone does not establish that the assistant or the UI answered.
  async function persisted(turns) {
    const deadline = Date.now() + 90000
    let events = []
    do {
      const result = await api('GET', path + '?offset=0&limit=1000')
      events = result.messages
      assert.equal(events.length, result.total_count)
      const finished = events.filter(e => e.type === 'result' && !e.parent_tool_use_id)
      assert(!finished.some(e => e.is_error), 'chat provider failed')
      if (finished.length >= turns) {
        const spoken = events.filter(e => e.type === 'user_message' ||
          (e.type === 'assistant_text' && e.parent_tool_use_id == null))
        const users = spoken.filter(e => e.type === 'user_message')
        assert.equal(users.length, turns)
        users.forEach((e, i) => assert(e.content.includes(prompts[i])))
        const words = spoken.filter(e => e.type === 'assistant_text').map(e => e.content).join('')
        assert.equal(words.split(answer).length - 1, turns, 'unexpected assistant transcript')
        return spoken.map(e => e.seq)
      }
      await delay(250)
    } while (Date.now() < deadline)
    assert.fail('chat did not finish, event types ' + events.map(e => e.type).join(','))
  }
  // The turns on the screen come from the stream or from the history: both must
  // say what is stored, once, and end when the turn does.
  async function compare(turns) {
    await page.waitForFunction(expected => {
      const said = voice => document.querySelectorAll('[data-chat-voice="' + voice + '"]').length
      return said('person') === expected && said('assistant') === expected &&
        !document.querySelector('.po-works, .po-talk-state')
    }, turns, { timeout: 90000 })
    const text = (await page.locator('[data-chat-voice] .po-prose').allTextContents()).join('')
    for (const prompt of prompts.slice(0, turns)) assert.equal(text.split(prompt).length - 1, 1)
    // Markdown can add a paragraph break between two provider chunks.
    const compact = s => s.replace(/\s+/gu, '')
    assert.equal(compact(text).split(compact(answer)).length - 1, turns)
  }

  await persisted(1)
  await compare(1)
  await submit('reply', prompts[1], path, { content: prompts[1] })
  const ranks = await persisted(2)
  await compare(2)

  // A legacy deep link in another workspace must be rejected before the
  // transcript is requested, even for this same signed-in account.
  await api('POST', '/api/workspaces', { name: 'Elsewhere', slug: 'elsewhere' })
  const other = await context.newPage()
  const reads = []
  other.on('request', r => { if (new URL(r.url()).pathname === path) reads.push(r.url()) })
  await other.goto('/workspace/elsewhere/chat/' + id)
  await byHeading(other, 'Conversation not found').waitFor()
  assert.equal(await other.locator('[data-chat-compose], [data-chat-voice]').count(), 0)
  assert.deepEqual(reads, [])
  await other.goto('/workspace/elsewhere/activity')
  await other.getByText('No conversations in this workspace', { exact: true }).waitFor()
  assert.equal(await other.locator('[data-chat-session]').count(), 0)
  await other.close()

  await page.goto(activity)
  const link = page.locator('[data-chat-session="' + id + '"] a.po-chats-name')
  await link.waitFor()
  assert.equal(await link.getAttribute('href'), '/next' + prefix + '/chat/' + id)
  assert.equal(await page.locator('[data-chat-session]').count(), 1)
  await page.locator('.po-top .po-line--open').waitFor()
  const title = 'Conversation visible after rename'
  await api('PATCH', one, { title })
  await link.filter({ hasText: title }).waitFor()
  // Keep the renamed conversation open on its original page. Task anchors
  // have their own editor and must not interrupt a live transcript.
  const taskPage = await context.newPage()
  const writes = await checkAnchors(taskPage, api, id, one, title)
  await taskPage.close()
  await link.filter({ hasText: title }).click()
  await byHeading(page, title).waitFor()
  await compare(2)
  await page.goto(prefix + '/chat/' + id + '/timeline')
  await byHeading(page, title).waitFor()
  await compare(2)
  await page.locator('.po-top .po-line--open').waitFor()
  await page.locator('.po-chat-one .po-line--open').waitFor()

  // W017. The provider has opened the stream but cannot answer until
  // after a real Stop click has ended this specific turn in storage.
  const marker = name => join(process.env.TMPDIR, 'chat-' + name)
  async function waitForMarker(name) {
    const deadline = Date.now() + 30000
    while (!existsSync(marker(name))) {
      assert(Date.now() < deadline, 'provider did not signal ' + name)
      await delay(50)
    }
  }
  const interrupts = []
  page.on('request', r => {
    const pathname = new URL(r.url()).pathname
    if (pathname.endsWith('/interrupt')) interrupts.push([r.method(), pathname, r.postDataJSON()])
  })
  await submit('reply', held, path, { content: held })
  await waitForMarker('held')
  const form = page.locator('[data-chat-compose="reply"]')
  const stop = form.getByRole('button', { name: 'Stop generating', exact: true })
  const delivery = response('POST', one + '/interrupt')
  await stop.click()
  const res = await delivery
  assert.equal(res.status(), 200)
  const outcome = await res.json()
  assert.equal(outcome.delivered, true)
  assert.equal(outcome.routed, 'local')
  const history = () => api('GET', path + '?offset=0&limit=1000')
  const deadline = Date.now() + 30000
  let interruption
  while (!(interruption = interrupted(await history(), ranks))) {
    assert(Date.now() < deadline, 'missing interrupted result while model held')
    await delay(100)
  }
  assert(!existsSync(marker('released')))
  writeFileSync(marker('release'), '', { flag: 'wx' })
  await waitForMarker('released')
  async function checkStopped() {
    await form.locator('button[type=submit]').waitFor()
    await page.locator('.po-works, .po-talk-state').waitFor({ state: 'detached' })
    await page.locator('[data-chat-voice="person"] .po-prose').filter({ hasText: held }).waitFor()
    assert.equal(await stop.count(), 0)
    assert.equal(await page.locator('[data-chat-voice="person"]').count(), 3)
    const text = (await page.locator('[data-chat-voice] .po-prose').allTextContents()).join('')
    for (const prompt of [...prompts, held]) assert.equal(text.split(prompt).length - 1, 1)
    const compact = s => s.replace(/\s+/gu, '')
    assert.equal(compact(text).split(compact(answer)).length - 1, 2)
    assert(!compact(text).includes(late), 'late response displayed')
    assert.deepEqual(interrupted(await history(), ranks), interruption)
  }
  await checkStopped()
  await page.reload()
  await byHeading(page, title).waitFor()
  await page.locator('.po-top .po-line--open').waitFor()
  await page.locator('.po-chat-one .po-line--open').waitFor()
  await checkStopped()
  assert.deepEqual(interrupts, [['POST', one + '/interrupt', {}]])
  assert.equal((await api('DELETE', one)).deleted, true)
  await byHeading(page, 'Conversation not found').waitFor()
  assert.equal(await page.locator('[data-chat-compose], [data-chat-voice]').count(), 0)
  assert.equal((await api('GET', sessions + '?workspace_slug=' + workspace)).total, 0)
  assert.deepEqual(errors, [])
  assert(scripts.size > 0 && [...scripts].every(p => p.startsWith('/next/') && !p.includes('/assets/')))
  console.log(JSON.stringify({ client: 'leptos', workspace, id, provider: 'local deterministic',
    turns: 2, ranks, interruption, foreignHistoryReads: reads.length, renamed: true, anchorWrites: writes.length, deleted: true, scripts: [...scripts] }))
}

;(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.PO_CHROMIUM })
  try { await qualify(browser) } finally { await browser.close() }
})().catch(error => { console.error(error); process.exitCode = 1 })
