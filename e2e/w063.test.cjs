'use strict'
const { test } = require('node:test')
const assert = require('node:assert/strict')
const { checkSnapshot } = require('./w063.cjs')

const catalog = { providers: [{
  id: 'before', kind: 'fixture', label: 'Original', builtin: false,
  is_default: true, allowed_for_project: false, health: { state: 'unknown' },
  models: [{ id: 'only' }]
}] }
const bodies = [{ host: 'form.invalid' }, { host: 'form.invalid', ssh_port: 2222 }]
const calls = bodies.map(body => ({ method: 'POST', path: '/api/chat/providers/ssh-host-key', body }))

test('W063 accepts the preserved catalogue and only the expected local requests', () => {
  checkSnapshot(catalog, calls, bodies)
})
for (const [name, change] of Object.entries({
  deletion: rows => rows.pop(),
  addition: rows => rows.push(rows[0]),
  id: rows => { rows[0].id = 'changed' },
  label: rows => { rows[0].label = 'Changed' },
  default: rows => { rows[0].is_default = false },
  permission: rows => { rows[0].allowed_for_project = true },
  models: rows => { rows[0].models = [] },
  health: rows => { rows[0].health.state = 'ok' }
})) {
  test('W063 rejects provider change on ' + name, () => {
    const changed = structuredClone(catalog)
    change(changed.providers)
    assert.throws(() => checkSnapshot(changed, calls, bodies), assert.AssertionError)
  })
}
for (const [name, change] of Object.entries({
  missing: rows => rows.pop(),
  duplicate: rows => rows.push(rows[0]),
  method: rows => { rows[0].method = 'PATCH' },
  operation: rows => { rows[0].path = '/api/chat/providers' },
  identifier: rows => { rows[0].body.id = 'other' },
  port: rows => { rows[1].body.ssh_port = 22 }
})) {
  test('W063 rejects request change on ' + name, () => {
    const changed = structuredClone(calls)
    change(changed)
    assert.throws(() => checkSnapshot(catalog, changed, bodies), assert.AssertionError)
  })
}
