'use strict'
// python3 e2e/launch.py --leptos-only node e2e/provider-checks-upgrade.cjs
// #13 cannot contact the configured endpoint. Only #62 may send the SDK's
// fixed tool probe, to a server owned by this process, without credentials.
const assert = require('node:assert/strict')
const { createServer } = require('node:http')
const { once } = require('node:events')
const { basename } = require('node:path')
const { chromium } = require('playwright')
const { env } = process
const baseURL = env.PO_TEST_URL
const providers = '/api/chat/providers'
const preview = '/api/chat/effective-capabilities/preview', test = providers + '/test'
const models = ['no-tools', 'fixture']
const probes = [], errors = [], writes = []
let catalogs = 0

const endpoint = createServer(async (req, res) => {
  try {
    assert(!req.headers.authorization && !req.headers['x-api-key'] && !req.headers.cookie)
    if (req.method === 'GET' && req.url === '/v1/models') {
      catalogs++
      res.writeHead(200, { 'Content-Type': 'application/json' })
      return res.end(JSON.stringify({ object: 'list',
        data: models.map(id => ({ id, context_length: 32768, input_modalities: ['text'] })) }))
    }
    assert.equal(req.method, 'POST')
    assert.equal(req.url, '/v1/chat/completions')
    let raw = ''
    for await (const chunk of req) raw += chunk
    const { model, tools, messages, stream } = JSON.parse(raw)
    assert(models.includes(model) && stream)
    assert.deepEqual(tools.map(t => t.function.name), ['ping'])
    assert.equal(messages.length, 1)
    assert.equal(messages[0].role, 'user')
    assert(JSON.stringify(messages[0].content).includes('Call the ping tool now.'))
    probes.push(model)
    const ok = model === 'fixture'
    const tool = { index: 0, id: 'check-1', type: 'function', function: { name: 'ping', arguments: '{}' } }
    const delta = ok ? { tool_calls: [tool] } : { content: 'No tools.' }
    const event = (delta, finish_reason) => 'data: ' + JSON.stringify({
      id: 'reply', object: 'chat.completion.chunk', created: 1, model,
      choices: [{ index: 0, delta, finish_reason }]
    }) + '\n\n'
    res.writeHead(200, { 'Content-Type': 'text/event-stream' })
    res.end(event({ role: 'assistant', ...delta }, null) +
      event({}, ok ? 'tool_calls' : 'stop') + 'data: [DONE]\n\n')
  } catch {
    errors.push('Unexpected request, credential or content at the test endpoint')
    res.writeHead(400).end()
  }
})

async function qualify(browser, base_url) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  async function api(path, data) {
    const response = await context.request.fetch(path, {
      method: data ? 'POST' : 'GET', data, headers, maxRedirects: 0
    })
    assert(response.ok(), path + ' gave ' + response.status())
    return response.json()
  }
  const id = 'preview-local', model = 'fixture'
  const draft = { kind: 'openai_compatible', base_url, credential_ref: 'none', default_model: model }
  // An actual saved target makes an accidental call from preview observable.
  await api(providers, { ...draft, id, label: 'Preview local' })
  async function snapshot() {
    return {
      ids: (await api(providers)).providers.map(p => p.id).sort(),
      saved: await api(providers + '/' + id),
      roles: await api('/api/chat/roles'),
      pool: await api('/api/chat/auto-models'),
      grants: await api('/api/chat/llm-consents'),
      sessions: (await api('/api/chat/sessions?workspace_slug=convergence&offset=0&limit=50')).total
    }
  }
  const before = await snapshot()
  assert.equal(before.sessions, 0)
  assert.equal(before.saved.id, id)
  assert.equal(before.saved.credential_ref, 'none')
  assert.deepEqual(before.grants, [])
  assert(!before.ids.includes('draft'))
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    const url = new URL(r.url())
    if (url.origin !== baseURL || (r.resourceType() === 'script' && !url.pathname.startsWith('/next/')))
      errors.push('Unexpected origin or script')
    if (r.method() !== 'GET' && url.pathname.startsWith('/api/')) writes.push(r.method() + ' ' + url.pathname)
  })
  const form = page.locator('dialog[open]')
  const field = name => form.getByLabel(name, { exact: true })
  const button = name => page.getByRole('button', { name, exact: true })
  const submit = form.locator('button[type=submit]')
  const alert = form.getByRole('alert'), status = form.getByRole('status')
  async function check(path, expected) {
    const sent = page.waitForResponse(r => r.url() === baseURL + path && r.request().method() === 'POST')
    await submit.click()
    const result = await sent
    assert.deepEqual(result.request().postDataJSON(), expected)
    assert.equal(result.status(), 200)
    return result.json()
  }
  await page.goto('/next/providers')
  await button('Preview').click()
  await field('Provider ID').fill(id)
  await field('Model').fill(model)
  await field('Project slug (optional)').fill('ws-proof')
  await field('Routing mode').selectOption('mixed')
  await form.locator('textarea').fill(id)
  await submit.click()
  await alert.filter({ hasText: 'one provider ID and model per line' }).waitFor()
  assert.deepEqual(writes, [])
  await form.locator('textarea').fill(models.map(m => id + ' ' + m).join('\n'))
  const { images } = await check(preview, {
    project_slug: 'ws-proof', provider_id: id, model, explicit_model: false, provider_imposed: false,
    routing_mode: 'mixed', routing_pool: models.map(model => ({ provider: id, model }))
  })
  assert.equal(images.value, false)
  assert.equal(images.source, 'snapshot')
  assert(['no_router', 'pool_unbuilt', 'not_routed'].includes(images.cause), images.cause)
  await status.getByText('Image support unconfirmed', { exact: true }).waitFor()
  assert.deepEqual(await status.locator('code').allTextContents(), [images.source, images.cause])
  await field('Pin model').check()
  await status.waitFor({ state: 'hidden' })
  await button('Cancel').click()
  await form.waitFor({ state: 'hidden' })
  assert.deepEqual(await snapshot(), before)
  assert.equal(catalogs, 0)
  assert.deepEqual(probes, [])
  assert.deepEqual(errors, [])

  await button('Test provider').click()
  await field('Base URL').fill(base_url + '?bad=1')
  await field('Model').fill('no-tools')
  await submit.click()
  await alert.filter({ hasText: 'without credentials' }).waitFor()
  assert.deepEqual(writes, ['POST ' + preview])
  await field('Base URL').fill(base_url)
  const failed = await check(test, { ...draft, default_model: 'no-tools' })
  assert.equal(failed.ok, false)
  assert.equal(failed.health.state, 'ok')
  assert.equal(failed.health.code, 'model_no_tools')
  assert.equal(failed.probe.tools, false)
  await alert.getByText('Provider test failed', { exact: true }).waitFor()
  await alert.getByText('model_no_tools', { exact: true }).waitFor()
  await field('Model').fill(model)
  await alert.waitFor({ state: 'hidden' })
  const passed = await check(test, draft)
  assert.equal(passed.ok, true)
  assert.equal(passed.health.state, 'ok')
  assert.deepEqual(passed.models.map(m => m.id).sort(), [...models].sort())
  assert.deepEqual(passed.probe, { tools: true, context_window: 32768 })
  await status.getByText('Provider and tools ready', { exact: true }).waitFor()
  await status.getByText('Context window 32768', { exact: true }).waitFor()
  for (const id of models) assert((await status.textContent()).includes(id))
  assert.deepEqual(writes, [preview, test, test].map(path => 'POST ' + path))
  assert.deepEqual(await snapshot(), before)
  assert(catalogs >= 2)
  assert.deepEqual(probes, models)
  assert.deepEqual(errors, [])
  console.log(JSON.stringify({ client: 'leptos', preview: images, previewRequestsToModel: 0,
    probes, catalogs, rejected: failed.health.code, context: passed.probe.context_window, sessions: 0 }))
}

async function main() {
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert(basename(env.TMPDIR).startsWith('po-ws-'))
  endpoint.listen(0, '127.0.0.1')
  await once(endpoint, 'listening')
  try {
    const browser = await chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM })
    try { await qualify(browser, 'http://127.0.0.1:' + endpoint.address().port + '/v1') }
    finally { await browser.close() }
  } finally {
    endpoint.close()
    endpoint.closeAllConnections()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
