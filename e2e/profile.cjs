// A clean, temporary Chromium profile for this fixture only. Browser-managed
// persistence between two binaries. No cookies are read, exported or injected.
const { readFileSync } = require('node:fs')
const { chromium } = require('playwright')
const { installGate } = require('./ws-gate.cjs')
const { setTimeout: delay } = require('node:timers/promises')
const assert = require('node:assert/strict')
const { url, profile, credentials, account, version, task, rounds } = JSON.parse(readFileSync(0, 'utf8'))
assert.equal(new URL(url).hostname, '127.0.0.1')
assert.equal(new URL(url).protocol, 'http:')
const path = '/workspace/upgrade/tasks/' + task

async function until(test, why) {
  const deadline = Date.now() + 45000
  while (!test()) {
    assert(Date.now() < deadline, why)
    await delay(50)
  }
}

async function loseOnMigratedScreen(context) {
  const page = await context.newPage()
  const gate = installGate(page)
  await gate.ready
  const path = '/workspace/upgrade/notes'
  await page.goto(path)
  const row = id => page.locator('.po-rows > li .po-row-link[href="/next' + path + '/' + id + '"]')
  const nav = [], evidence = [], errors = []
  page.on('pageerror', error => errors.push(error.message))
  for (const change of rounds[0]) await row(change.id).waitFor()
  page.on('framenavigated', frame => nav.push(frame.url()))
  for (const [index, changes] of rounds.entries()) {
    await until(() => gate.auth === 1 && gate.idle(), 'no ready WebSocket and settled snapshot')
    const before = async () => {
      for (const {id, previous} of changes) assert.equal((await row(id).innerText()).trim(), previous)
    }
    await before()
    gate.ids.clear()
    const {dropped, delivered} = gate
    gate.lose = true
    console.log('ready-for-migrated-note ' + index)
    await until(() => changes.every(n => gate.ids.has(n.id)), 'missing targeted data at relay')
    await before()
    const [first, ...others] = changes
    const sequence = await gate.recover('upgrade', first.id, first.content, others)
    for (const {id, content} of changes) {
      await row(id).filter({ hasText: content }).waitFor()
      assert.equal((await row(id).innerText()).trim(), content)
    }
    assert.deepEqual([gate.auth,gate.delivered,gate.signals], [1,delivered,0])
    assert.deepEqual(gate.errors, [])
    assert.deepEqual(errors, [])
    assert.deepEqual(nav, [])
    evidence.push({ids: changes.map(n => n.id), dropped: gate.dropped - dropped,
      sequence, checkpoint: gate.checkpoint})
  }
  console.log(JSON.stringify({phase: 'upgraded-profile', same_root_account: true, version, task, rounds: evidence,
    dropped: gate.dropped, sequence: evidence.at(-1).sequence, checkpoint: gate.checkpoint}))
}

async function run() {
  const context = await chromium.launchPersistentContext(profile, {
    headless: true, baseURL: url, locale: 'en-US', executablePath: process.env.PO_CHROMIUM || undefined
  })
  try {
    const page = await context.newPage()
    if (credentials) {
      // The released binary serves its real password endpoint without a UI.
      await page.goto('/health')
      const status = await page.evaluate(async data => {
        const response = await fetch('/auth/login', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          credentials: 'same-origin', body: JSON.stringify(data)
        })
        return response.status
      }, credentials)
      assert.equal(status, 200)
      return
    }
    const calls = []
    page.on('response', r => {
      const endpoint = new URL(r.url()).pathname
      if (['/auth/login', '/auth/refresh', '/auth/me'].includes(endpoint)) {
        calls.push([endpoint, r.status()])
      }
    })
    const renewed = page.waitForResponse(r => r.url() === url + '/auth/me')
    await page.goto(path)
    const me = await (await renewed).json()
    assert(account && me.id === account.id && me.email === account.email && me.is_root === true,
      'the upgraded profile belongs to a different account')
    await page.locator('h1').filter({ hasText: 'Vérifier' }).last().waitFor()
    await page.getByText('Relire', { exact: true }).first().waitFor()
    assert.equal(new URL(page.url()).pathname, '/next' + path)
    assert.deepEqual(calls, [['/auth/refresh', 200], ['/auth/me', 200]])
    await page.close()
    await loseOnMigratedScreen(context)
  } finally {
    await context.close()
  }
}
run().catch(error => { console.error(error); process.exitCode = 1 })
