'use strict'

const assert = require('node:assert/strict')
const test = require('node:test')
const { runInNewContext } = require('node:vm')
const { waitForTranscript } = require('./chat-transcript.cjs')

const expected = [
  { voice: 'person', text: 'first question' },
  { voice: 'assistant', text: 'first answer' },
  { voice: 'person', text: 'next question' },
  { voice: 'assistant', text: 'next answer' }
]
const rows = expected.map(({ voice, text }) => ({
  dataset: { chatVoice: voice },
  querySelectorAll: selector => {
    assert.equal(selector, ':scope > .po-prose, :scope > .po-bubble > .po-prose')
    return text.split(' ').map(textContent => ({ textContent }))
  }
}))
const page = (turns, working = false) => ({
  async waitForFunction(fn, input, options) {
    assert.equal(options.timeout, 90000)
    const document = {
      querySelector: selector => working && selector === '.po-works, .po-talk-state',
      querySelectorAll: selector => selector === 'li[data-chat-voice]' ? turns : []
    }
    if (!runInNewContext('(' + fn + ')(input)', { document, input })) throw new Error('incomplete')
  }
})

test('two turns with several prose fragments', () => waitForTranscript(page(rows), expected))
for (const [name, list, working] of [
  ['extra reply', [...rows, rows[1]]],
  ['missing question', rows.slice(1)],
  ['out of order', [rows[2], rows[1], rows[0], rows[3]]],
  ['an old answer twice', [...rows.slice(0, 3), rows[1]]],
  ['a reply still streaming', rows, true]
]) test(name, () => assert.rejects(waitForTranscript(page(list, working), expected), /incomplete/))
