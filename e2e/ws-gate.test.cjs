const assert = require('node:assert/strict')
const { EventEmitter } = require('node:events')
const test = require('node:test')
const { installGate } = require('./ws-gate.cjs')

// Model Playwright's request start and response completion independently.
// Do not let these controls talk to a live PO instance.
function setup(content) {
  const page = new EventEmitter()
  page.routeWebSocket = () => Promise.resolve()
  const gate = installGate(page)
  gate.ids.add('n')
  gate.lose = true
  gate.connections.add({ last: '9' })
  gate.checkpoints = 1
  const url = 'http://127.0.0.1/api/notes?snapshot=true&workspace_slug=w&offset=0'
  const read = (path = url) => ({
    method: () => 'GET', url: () => path, response: async () => ({
      ok: () => true, finished: async () => null,
      json: async () => ({ revision: 'r2', items: [{ id: 'n', content }] }),
    }),
  })
  page.waitForRequest = async predicate => {
    assert(!predicate(read()), 'a request started before the checkpoint was accepted')
    gate.checkpoints++
    gate.checkpoint = '8'
    assert(!predicate(read()), 'wrong sequence')
    gate.checkpoint = '9'
    assert(!predicate(read(url.replace('slug=w', 'slug=x'))), 'wrong workspace')
    assert(!predicate(read(url.replace('offset=0', 'offset=100'))), 'wrong page')
    assert(!predicate(read(url.replace('true', 'false'))), 'not a snapshot')
    const fresh = read()
    assert(predicate(fresh))
    return fresh
  }
  return { page, gate, read }
}

test('do not start the write while a login snapshot can still arrive', async () => {
  const { page, gate, read } = setup('new')
  gate.lose = false
  const old = read()
  page.emit('request', old)
  assert(!gate.idle())
  page.emit('requestfinished', old)
  assert(gate.idle())
  gate.lose = true
  assert.equal(await gate.recover('w', 'n', 'new'), '9')
})

test('end HTTP-only recovery even when the first ordinary checkpoint has not arrived', async () => {
  const { gate } = setup('new')
  gate.checkpoints = 0
  assert(!gate.idle())
  assert.equal(await gate.recover('w', 'n', 'new'), '9')
  assert(gate.idle())
  assert.equal(gate.lose, false)
  assert.equal(gate.signals, 0)
})

test('a late successful HTTP response with the previous content fails', async () => {
  const { gate } = setup('old')
  await assert.rejects(gate.recover('w', 'n', 'new'), /expected change/)
})

test('reject a recovery snapshot containing only the first concurrent write', async () => {
  const { gate } = setup('new')
  gate.ids.add('other')
  await assert.rejects(gate.recover('w', 'n', 'new', [{id: 'other', content: 'also new'}]), /expected change/)
})

test('the previous round cannot stand in for another dropped write', async () => {
  const { gate } = setup('new')
  gate.ids.clear()
  gate.ids.add('other')
  await assert.rejects(gate.recover('w', 'n', 'new', [{id: 'other', content: 'again'}]), /not dropped/)
})
