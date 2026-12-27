'use strict'
// Only the isolated Leptos test entry point, in an offline context. No
// navigation, no server, no user profile, no requests even to loopback.
const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')
const { join } = require('node:path')
const host = 'form.invalid'
const route = '/api/chat/providers/ssh-host-key'

function checkSnapshot(catalogue, requests, bodies) {
  assert.deepEqual(catalogue, { providers: [{
    id: 'before', kind: 'fixture', label: 'Original', builtin: false,
    is_default: true, allowed_for_project: false, health: { state: 'unknown' },
    models: [{ id: 'only' }]
  }] })
  assert.deepEqual(requests, bodies.map(body => ({ method: 'POST', path: route, body })))
}

async function exercise(page) {
  const calls = []
  const check = async () => checkSnapshot(
    JSON.parse(await page.locator('#providers').textContent()),
    JSON.parse(await page.locator('#calls').textContent()), calls)
  const open = async () => {
    await page.locator('#open').click()
    await page.locator('dialog[open]').waitFor()
    await check()
  }
  const submit = page.locator('dialog button[type=submit]')
  const close = async () => {
    await page.locator('dialog footer button[type=button]').click()
    await page.locator('dialog').waitFor({ state: 'detached' })
    await check()
  }
  const target = page.getByLabel('Fixture host', { exact: true })
  const port = page.getByLabel('Optional port', { exact: true })
  const report = page.locator('[role=status]')
  const alert = page.locator('[role=alert]')
  const success = async body => {
    await submit.click()
    await report.waitFor()
    calls.push(body)
    await check()
    assert.equal(await alert.count(), 0)
    assert.equal(await page.locator('#observed-key').textContent(), 'synthetic <public label>')
    assert.equal(await page.locator('#observed-fingerprint').textContent(), 'synthetic & unconfirmed')
    assert.equal(await page.locator('[role=status] strong').textContent(), 'Unverified host identity')
    assert.equal(await page.locator('code *, [role=status] button, [role=status] a').count(), 0)
  }

  await check()
  await open()
  await target.fill(host)
  await close() // Cancellation cannot write.
  await open()
  assert.equal(await target.inputValue(), '')
  for (const [name, number] of [['', ''], ['different.invalid', ''], [host, '0'], [host, '65536']]) {
    await target.fill(name)
    await port.fill(number)
    await submit.click()
    await alert.waitFor()
    assert.equal(await report.count(), 0)
    await check()
  }
  await port.fill('')
  await success({ host })
  await port.fill('2222')
  await report.waitFor({ state: 'detached' })
  await success({ host, ssh_port: 2222 })
  await page.locator('#deny').click()
  await report.waitFor({ state: 'detached' })
  await submit.click()
  await alert.waitFor()
  calls.push({ host, ssh_port: 2222 })
  await check()
  assert.equal(await report.count(), 0)
  await close()
  await open()
  assert.equal(await target.inputValue(), '')
  assert.equal(await port.inputValue(), '')
  assert.equal(await page.locator('[role=status], [role=alert]').count(), 0)
  await close()
  return { operation: 'W063', transport: 'in-memory', submissions: calls.length,
    providerCatalogue: 'unchanged', realServer: false, productionUI: false }
}

module.exports = { checkSnapshot, exercise }

async function run(directory) {
  const { chromium } = require('playwright')
  const browser = await chromium.launch({ headless: true })
  try {
    const context = await browser.newContext({ offline: true, serviceWorkers: 'block' })
    const requests = [], errors = []
    context.on('request', r => requests.push(r.method()))
    await context.route('**/*', route => route.abort())
    const page = await context.newPage()
    page.setDefaultTimeout(10000)
    page.on('pageerror', e => errors.push(e.message))
    const glue = readFileSync(join(directory, 'w063.js'), 'utf8')
    const bytes = readFileSync(join(directory, 'w063_bg.wasm')).toString('base64')
    await page.evaluate(glue + '\nwindow.startFixture = wasm_bindgen; void 0')
    await page.evaluate(async data => {
      const module_or_path = Uint8Array.from(atob(data), c => c.charCodeAt(0))
      await window.startFixture({ module_or_path })
    }, bytes)
    const result = await exercise(page)
    await context.close()
    assert.deepEqual(requests, [])
    assert.deepEqual(errors, [])
    console.log(JSON.stringify({ client: 'leptos', browser: 'chromium', networkRequests: requests.length, ...result }))
  } finally { await browser.close() }
}

if (require.main === module) run(process.argv[2]).catch(e => { console.error(e); process.exitCode = 1 })
