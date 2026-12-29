// PO_TEST_CHAT=1 python3 e2e/launch.py --leptos-only node e2e/activity.cjs
// A fresh authenticated PO + Obrain, with only the language model supplied
// by tests/parite. No intercepted HTTP request or synthetic browser event.
const assert = require('node:assert/strict')
const { setTimeout: delay } = require('node:timers/promises')
const { chromium } = require('playwright')

const baseURL = process.env.PO_TEST_URL
const workspace = process.env.PO_TEST_WORKSPACE
const origin = process.env.PO_TEST_CHAT_ORIGIN
const answer = process.env.PO_TEST_CHAT_ANSWER
for (const name of ['PO_TEST_CHAT', 'PO_ISOLATED_OBRAIN', 'PO_LEPTOS_ONLY']) {
  assert.equal(process.env[name], '1', name)
}
for (const address of [baseURL, origin]) {
  const local = new URL(address)
  assert.equal(local.hostname, '127.0.0.1')
  assert.equal(local.protocol, 'http:')
  assert(local.port && local.origin === address)
}
assert(answer && workspace)
const sessions = '/api/chat/sessions'
const prefix = '/workspace/' + encodeURIComponent(workspace)
const activity = prefix + '/activity'
const local = '/next' + activity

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
  const now = response('GET', '/api/activity/snapshot')
  const waits = response('GET', '/api/attention')
  await page.locator('button[type=submit]').click()
  const auth = await login
  assert(auth.ok(), 'password login failed')
  const headers = { Authorization: 'Bearer ' + (await auth.json()).token }
  for (const asked of [await now, await waits]) {
    assert(asked.ok())
    assert.equal(new URL(asked.url()).searchParams.get('workspace_slug'), workspace)
  }
  assert.equal((await (await now).json()).counts.total, 0)
  const nothing = tab => tab.locator('#running').getByText('Nothing is running', { exact: true })
  await nothing(page).waitFor()
  await page.locator('.po-live--open').waitFor()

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
  const opened = await submit('new', prompts[0], sessions, { workspace_slug: workspace, message: prompts[0] })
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

  // A plan is carried out from its page, by the same model, and its run is followed there: nobody says where the project is.
  const wsProof = (await api('GET', '/api/projects/ws-proof')).id
  const plan = await api('POST', '/api/plans', { title: 'Two steps', description: 'fixture', project_id: wsProof })
  const task = await api('POST', '/api/plans/' + plan.id + '/tasks', { title: 'Say it once', description: 'Answer, and nothing else.' })
  await page.goto(prefix + '/plans/' + plan.id + '/runner')
  const row = page.locator('.po-wave .po-row').filter({ hasText: 'Say it once' })
  await row.getByText('Pending', { exact: true }).waitFor()
  await page.locator('.po-thing-does').getByRole('button', { name: 'Launch', exact: true }).click()
  const sheet = page.locator('dialog')
  await sheet.locator('select').first().selectOption('essai')
  await sheet.locator('input').fill('100 000')
  const starts = response('POST', '/api/plans/' + plan.id + '/run')
  await sheet.locator('button[type=submit]').click()
  const started = await starts
  assert.equal(started.status(), 202, await started.text())
  assert.deepEqual(started.request().postDataJSON(),
    { cwd: '.', triggered_by: 'manual', provider: 'essai', max_tokens: 100000 })
  let run
  for (const until = Date.now() + 120000; Date.now() < until; await delay(500)) {
    [run] = await api('GET', '/api/plans/' + plan.id + '/runs?limit=1')
    if (run && run.status !== 'running') break
  }
  assert(run.completed_at, 'the run did not end')
  assert(run.cwd && run.cwd !== '.', 'the run has no directory')
  const did = await api('GET', '/api/runs/' + run.run_id + '/agent-executions')
  assert(did.length > 0 && did.every(it => it.task_id === task.id && it.session_id), JSON.stringify([run, did]))
  // A task is not given the commits that were there before it.
  assert.deepEqual(did.flatMap(it => it.commits), [])
  await row.getByRole('link', { name: 'Open the conversation' }).waitFor()
  await row.getByRole('button', { name: 'Details' }).click()
  await row.locator('.po-ran').first().waitFor()
  // Its conversation is called as it is, and not as what every assistant of a run is told.
  assert.equal((await api('GET', sessions + '/' + did[0].session_id)).title, 'Say it once')
  for (const it of did) await api('DELETE', sessions + '/' + it.session_id)

  // The day: a task is put in it from what is ready, begun and done there, and the sentence on top follows. A question
  // that is asked from there begins a conversation beside the page.
  const later = await api('POST', '/api/plans', { title: 'By hand', description: 'fixture', project_id: wsProof })
  await api('PATCH', '/api/plans/' + later.id, { status: 'in_progress' })
  const mine = await api('POST', '/api/plans/' + later.id + '/tasks', { title: 'Do it by hand', description: 'One step.' })
  await page.goto(prefix)
  assert.equal(new URL(page.url()).pathname, '/next' + prefix + '/today')
  const says = text => page.locator('.po-word-says').filter({ hasText: text }).waitFor()
  await page.locator('.po-picks').getByRole('button', { name: /^Up next/ }).click()
  const ready = page.locator('.po-row').filter({ hasText: 'Do it by hand' })
  await ready.getByRole('button', { name: 'Add to my day' }).click()
  await says('One task is left today')
  await ready.getByRole('button', { name: 'Begin' }).click()
  await ready.getByText('In Progress', { exact: false }).first().waitFor()
  assert.equal((await api('GET', '/api/tasks/' + mine.id)).task.status, 'in_progress')
  await api('PATCH', '/api/tasks/' + mine.id, { status: 'completed' })
  await says('All that was planned is done')
  await page.getByLabel('Ask an assistant', { exact: true }).fill('Activity from the day')
  const begins = response('POST', sessions)
  await page.locator('.po-day-ask button[type=submit]').click()
  const asked = await begins
  assert(asked.ok(), await asked.text())
  assert.equal(asked.request().postDataJSON().message, 'Activity from the day')
  await page.waitForFunction(() => document.querySelectorAll('[data-chat-voice="assistant"]').length === 1 &&
    !document.querySelector('.po-works, .po-talk-state'), null, { timeout: 90000 })
  await api('DELETE', sessions + '/' + (await asked.json()).session_id)
  await page.goto(activity)
  await page.locator('.po-live--open').waitFor()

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
  await nothing(other).waitFor()
  assert.equal(await other.locator('#running .po-row, .po-told').count(), 0)
  await other.close()

  // What works is there with its name, the journal says it, and it opens over the page.
  await page.goto(activity)
  const link = page.locator('#running .po-row a.po-row-link')
  await link.waitFor()
  assert.equal(await link.getAttribute('href'), local + '/' + id)
  assert.equal(await link.count(), 1)
  await page.locator('.po-told a[href="' + local + '/' + id + '"]').first().waitFor()
  await page.locator('.po-top .po-line--open').waitFor()
  const title = 'Conversation visible after rename'
  await api('PATCH', one, { title })
  await link.filter({ hasText: title }).click()
  await page.waitForURL(url => url.pathname === local && url.searchParams.get('chat') === id)
  await byHeading(page, title).waitFor()
  await compare(2)
  await page.goto(prefix + '/chat/' + id + '/timeline')
  await byHeading(page, title).waitFor()
  await compare(2)
  await page.locator('.po-top .po-line--open').waitFor()
  assert.equal((await api('DELETE', one)).deleted, true)
  await byHeading(page, 'Conversation not found').waitFor()
  assert.equal(await page.locator('[data-chat-compose], [data-chat-voice]').count(), 0)
  assert.equal((await api('GET', sessions + '?workspace_slug=' + workspace)).total, 0)
  assert.deepEqual(errors, [])
  assert(scripts.size > 0 && [...scripts].every(p => p.startsWith('/next/') && !p.includes('/assets/')))
  console.log(JSON.stringify({ client: 'leptos', workspace, id, provider: 'local deterministic',
    turns: 2, ranks, foreignHistoryReads: reads.length, renamed: true, deleted: true, scripts: [...scripts] }))
}

;(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.PO_CHROMIUM })
  try { await qualify(browser) } finally { await browser.close() }
})().catch(error => { console.error(error); process.exitCode = 1 })
