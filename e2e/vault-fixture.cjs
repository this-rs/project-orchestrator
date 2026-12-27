'use strict'
// Test-only WASM, with four fixed native intents. The shipped vault route
// never sees a proof or a value, nor can this test page request one.
const assert = require('node:assert/strict')
const { createInterface } = require('node:readline')
const { join } = require('node:path')

const steps = [
  ['Create test item', 'putSecret', '204 · 1 item'],
  ['Grant for ten minutes', 'createGrant', '201 · 1 grant'],
  ['Decline request', 'answer', '200 · declined'],
  ['Delete test item', 'deleteSecret', '204 · 0 items']
]

async function check(open) {
  const replies = createInterface({ input: process.stdin, terminal: false })
  const stream = replies[Symbol.asyncIterator]()
  let current = -1
  let calls = 0
  let failed = false
  const confirm = async name => {
    if (failed || calls !== current || name !== steps[current]?.[1]) {
      failed = true
      throw new Error('unexpected command')
    }
    const expected = steps[calls++]
    process.stdout.write(expected[1] + '\n')
    const reply = await stream.next()
    if (reply.done || reply.value !== expected[2]) {
      failed = true
      throw new Error('invalid receipt')
    }
    return reply.value
  }
  let ui
  try {
    ui = await open(confirm)
    await ui.state('Ready', 0)
    assert.equal(calls, 0)
    for (const [label, , receipt] of steps) {
      current++
      await ui.click(label)
      await ui.state(receipt, current + 1)
      assert.equal(calls, current + 1)
      assert.equal(failed, false)
    }
  } finally {
    replies.close()
    await ui?.close()
  }
  assert.equal(failed, false)
  assert.equal(calls, 4)
}

async function chromiumPage(confirm) {
  const { chromium } = require('playwright')
  const browser = await chromium.launch({ headless: true, executablePath: process.env.PO_CHROMIUM })
  try {
    const page = await browser.newPage()
    page.setDefaultTimeout(15000)
    const files = process.env.PO_W089_UI
    let bad = false
    page.on('pageerror', () => { bad = true })
    await page.exposeFunction('confirmFixtureWrite', confirm)
    // The test uses no external service and no listening port. Only two
    // immutable files in the CI output and an empty document are served.
    const host = 'http://w089.invalid'
    await page.route('**/*', route => {
      const req = route.request()
      if (req.method() === 'GET') {
        if (req.url() === host + '/') return route.fulfill({
          contentType: 'text/html',
          body: '<!doctype html><meta charset="utf-8"><link rel="icon" href="data:,"><body></body>'
        })
        if (req.url() === host + '/w089.js') return route.fulfill({
          contentType: 'text/javascript', path: join(files, 'w089.js')
        })
        if (req.url() === host + '/w089_bg.wasm') return route.fulfill({
          contentType: 'application/wasm', path: join(files, 'w089_bg.wasm')
        })
      }
      bad = true
      return route.abort()
    })
    await page.goto(host + '/')
    await page.addScriptTag({ url: host + '/w089.js' })
    await page.evaluate(async () => { await wasm_bindgen({ module_or_path: '/w089_bg.wasm' }) })
    return {
      async state(receipt, next) {
        await page.waitForFunction(text => document.querySelector('output')?.textContent === text, receipt)
        const buttons = await page.locator('button').evaluateAll(nodes => nodes.map(n => [n.textContent, n.disabled]))
        assert.deepEqual(buttons, steps.map(([name], index) => [name, index !== next]))
        assert.equal(await page.locator('input, textarea, a').count(), 0)
        assert.equal(bad, false)
      },
      click: name => page.getByRole('button', { name, exact: true }).click(),
      close: () => browser.close()
    }
  } catch (error) {
    await browser.close()
    throw error
  }
}

module.exports = { check, steps }
if (require.main === module) {
  check(chromiumPage).catch(() => {
    console.error('W089 browser confirmation failed')
    process.exitCode = 1
  })
}
