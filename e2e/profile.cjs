// A clean, temporary Chromium profile for this fixture only. Browser-managed
// persistence between two binaries. No cookies are read, exported or injected.
const { readFileSync } = require('node:fs')
const { chromium } = require('playwright')
const { installGate } = require('./ws-gate.cjs')
const { setTimeout: delay } = require('node:timers/promises')
const assert = require('node:assert/strict')
const { url, profile, credentials, version, task, note } = JSON.parse(readFileSync(0, 'utf8'))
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
  const row = page.locator('.po-rows > li .po-row-link[href="/next' + path + '/' + note.id + '"]')
  await row.waitFor()
  await until(() => gate.auth === 1 && gate.idle(), 'no ready WebSocket and settled snapshot')
  assert.equal((await row.innerText()).trim(), note.before)
  const nav = []
  page.on('framenavigated', frame => nav.push(frame.url()))
  gate.lose = true
  const delivered = gate.delivered
  console.log('ready-for-migrated-note')
  await until(() => gate.ids.has(note.id), 'the targeted change never reached the relay')
  assert.equal((await row.innerText()).trim(), note.before, 'screen was not stale')
  const sequence = await gate.recover('upgrade', note.id, note.after)
  await row.filter({ hasText: note.after }).waitFor()
  assert.equal((await row.innerText()).trim(), note.after)
  assert.deepEqual([gate.auth,gate.delivered,gate.signals], [1,delivered,0])
  assert.deepEqual(gate.errors, [])
  assert.deepEqual(nav, [])
  console.log(JSON.stringify({ phase: 'upgraded-profile', version, task, note: note.id,
    dropped: gate.dropped, sequence, checkpoint: gate.checkpoint }))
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
    await page.goto(path)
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
