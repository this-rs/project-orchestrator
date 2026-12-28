'use strict'
const { test } = require('node:test')
const assert = require('node:assert/strict')
const { checkedWrites } = require('./vault-upgrade.cjs')

const sample = [
  'create fixture POST /init',
  'create fixture PUT /secrets/temporary-item',
  'create fixture POST /grants',
  'create browser POST /lock',
  'create fixture POST /unlock',
  'create fixture PUT /secrets/temporary-item',
  'reopen fixture DELETE /grants/:id',
  'reopen fixture POST /unlock',
  'reopen fixture DELETE /secrets/temporary-item',
  'reopen browser POST /lock'
]

test('management calls are not reported as Leptos form submissions', () => {
  const report = checkedWrites(sample)
  assert.deepEqual(report.w089.browser, [])
  assert.deepEqual(report.w089.fixture, ['putSecret', 'createGrant', 'deleteSecret'])
  assert.deepEqual(report.w089.missing, ['answer'])
  assert.equal(report.agentRequests, 0)
})

for (const [label, change] of [
  ['a missing grant', a => a.splice(2, 1)],
  ['a missing metadata replacement', a => a.splice(5, 1)],
  ['a repeated deletion', a => a.push(a[8])],
  ['a lock in the wrong phase', a => { a[9] = a[3] }],
  ['a form write instead of a fixture', a => { a[1] = a[1].replace('fixture', 'browser') }],
  ['a misdirected revocation', a => { a[6] = 'reopen fixture DELETE /grants/wrong' }],
  ['an unexpected browser read', a => a.push('create browser GET /unexpected')],
  ['a write after the second restart', a => a.push('verify deletion browser POST /lock')]
]) {
  test('rejects ' + label + ' without echoing observations', () => {
    const copy = sample.slice()
    change(copy)
    assert.throws(() => checkedWrites(copy), { message: 'check failed' })
  })
}
