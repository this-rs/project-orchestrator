'use strict'

// Playwright serializes this function. Keep it independent of the Node scope.
// Only top-level speech belongs to the transcript. A folded thought, a tool
// rendering and a provider banner are not additional conversational replies.
function transcript(expected) {
  const working = !!document.querySelector('.po-works, .po-talk-state')
  const compact = text => text.replace(/\s+/gu, '')
  const rows = [...document.querySelectorAll('li[data-chat-voice]')]
  const turns = rows.map(row => ({
    voice: row.dataset.chatVoice,
    text: compact([...row.querySelectorAll(':scope > .po-prose, :scope > .po-bubble > .po-prose')]
      .map(body => body.textContent).join(''))
  }))
  if (expected !== null) {
    return !working && turns.length === expected.length &&
      turns.every(({ voice, text }, i) => voice === expected[i].voice && text === compact(expected[i].text))
  }
  // Timeout diagnostics must never include prompts, model output, IDs or URLs.
  return {
    working,
    connected: !!document.querySelector('.po-chat-one .po-line--open'),
    rows: document.querySelectorAll('.po-chat-one .po-turns > li').length,
    people: turns.filter(t => t.voice === 'person').length,
    assistants: turns.filter(t => t.voice === 'assistant').length,
    empty: turns.filter(t => !t.text).length,
    alerts: document.querySelectorAll('.po-chat-one [role=alert]').length
  }
}

async function waitForTranscript(page, expected) {
  try {
    await page.waitForFunction(transcript, expected, { timeout: 90000 })
  } catch (error) {
    if (error.name === 'TimeoutError') {
      const observed = await page.evaluate(transcript, null).catch(() => null)
      console.error('Transcript timeout', { expected: expected.length, observed })
    }
    throw error
  }
}

module.exports = { waitForTranscript }
