// Test only the adapter contract, independently from the Tauri host.
const { test } = require('node:test')
const assert = require('node:assert/strict')
const vm = require('node:vm')
const { readFileSync } = require('node:fs')
const { join } = require('node:path')
const { setImmediate: tick } = require('node:timers/promises')
const source = readFileSync(join(__dirname, 'native.js'), 'utf8')

function load(invoke, at = 'http://tauri.localhost/index.html') {
  const location = new URL(at)
  const history = { replaceState: (state, title, path) => { location.href = new URL(path, location) } }
  const window = {
    __TAURI__: { core: { invoke, Channel: class {} } },
    fetch: async () => new Response('asset'),
  }
  vm.runInNewContext(source, {
    window, history, location, EventTarget, Event, MessageEvent, Request, Response,
    URL, btoa, atob, Uint8Array,
  })
  return { window, location }
}

test('only the app origin obtains IPC, and only for PO requests', async () => {
  let count = 0
  const invoke = async (command, { request }) => {
    count++
    assert.equal(command, 'po_request')
    assert.equal(request.path, '/api/projects?limit=2')
    assert.equal(request.method, 'POST')
    assert.equal(request.body, '{"name":"example"}')
    assert.equal(JSON.stringify(request.headers), '[["content-type","application/json"]]')
    return { status: 201, headers: [['content-type', 'application/json']], body: '{"id":7}' }
  }
  const { window, location } = load(invoke)
  assert.equal(location.pathname, '/next/')
  const req = new Request(new URL('/api/projects?limit=2', location), {
    method: 'POST', headers: { 'content-type': 'application/json', 'x-extra': 'ignored' },
    body: JSON.stringify({ name: 'example' }),
  })
  const response = await window.fetch(req)
  assert.equal(response.status, 201)
  assert.deepEqual(await response.json(), { id: 7 })
  assert.equal(await (await window.fetch('/next/po.wasm')).text(), 'asset')
  assert.equal(await (await window.fetch('https://example.org/api/projects')).text(), 'asset')
  assert.equal(load(invoke, 'https://example.org/').window.WebSocket, undefined)
  assert.equal(count, 1)
})

test('binary uploads and response bodies survive in-process transport', async () => {
  const bytes = Uint8Array.of(255, 0, 3)
  const { window } = load(async (_, { request }) => {
    assert.equal(request.bodyBase64, '/wAD')
    return { status: 200, headers: [], bodyBase64: request.bodyBase64 }
  })
  const req = new Request('http://tauri.localhost/api/documents', { method: 'POST', body: bytes })
  const result = await window.fetch(req)
  assert.deepEqual(new Uint8Array(await result.arrayBuffer()), bytes)
})

test('only the local host exposes the saved choices, separately from live HTTP state', async () => {
  const calls = []
  const preferences = { port: 7182, http_enabled: false, auto_update_app: false,
    auto_update_cli: true, custom_cli: false, custom_path: true }
  const invoke = async name => {
    calls.push(name)
    return { preferences, http: { listening: false, port: 0 } }
  }
  assert.equal(load(invoke, 'https://example.org/next/settings').window.__PO_DESKTOP_PREFERENCES__, undefined)
  const withoutIPC = load(undefined)
  assert.equal(withoutIPC.window.__PO_DESKTOP_PREFERENCES__, undefined)
  assert.equal(withoutIPC.window.WebSocket, undefined)
  assert.equal(withoutIPC.location.pathname, '/index.html')
  const { window } = load(invoke, 'tauri://localhost/index.html')
  assert.deepEqual(calls, [])
  assert.deepEqual(JSON.parse(await window.__PO_DESKTOP_PREFERENCES__()), preferences)
  assert.deepEqual(calls, ['po_transport'])
  assert.throws(() => Object.defineProperty(window, '__PO_DESKTOP_PREFERENCES__', { value: null }))
})

test('an early channel frame stays ordered until ready can be sent', async () => {
  const sent = [], received = []
  const { window } = load(async (command, payload) => {
    if (command === 'po_ws_open') {
      assert.equal(payload.path, '/ws/events?continuity=1')
      payload.onEvent.onmessage({ event: 'open' })
      payload.onEvent.onmessage({ event: 'text', data: 'auth_ok' })
      return 23
    }
    sent.push([command, payload.id, payload.data])
  }, 'tauri://localhost/index.html')
  const socket = new window.WebSocket('ws://localhost/ws/events?continuity=1')
  socket.onopen = () => { received.push('open'); socket.send('ready') }
  socket.onmessage = event => received.push(event.data)
  socket.onclose = () => received.push('close')
  await tick()
  socket.close()
  await tick()
  assert.deepEqual(sent, [['po_ws_send', 23, 'ready'], ['po_ws_close', 23, undefined]])
  assert.deepEqual(received, ['open', 'auth_ok', 'close'])
  assert.throws(() => new window.WebSocket('ws://example.org/ws/events'))
  assert.throws(() => new window.WebSocket('ws://localhost/ws/run/' + '0'.repeat(36)))
})

test('leaving before the upgrade releases the native channel once', async () => {
  const closed = []
  const { window } = load(async (command, payload) => {
    if (command === 'po_ws_open') {
      payload.onEvent.onmessage({ event: 'open' })
      return 5
    }
    closed.push(payload.id)
  })
  const socket = new window.WebSocket('ws://tauri.localhost/ws/events')
  let opened = false
  socket.onopen = () => { opened = true }
  socket.close()
  socket.close()
  await tick()
  assert.equal(opened, false)
  assert.deepEqual(closed, [5])
})

test('one conversation is followed as the changes are', async () => {
  const id = '0b6f0c3e-1d2a-4c1a-9a41-0f7a1c8b2d31', paths = []
  const { window } = load(async (command, payload) => {
    if (command === 'po_ws_open') { paths.push(payload.path); return 7 }
  }, 'tauri://localhost/index.html')
  const socket = new window.WebSocket('ws://localhost/ws/chat/' + id + '?last_event=42')
  await tick()
  socket.close()
  assert.deepEqual(paths, ['/ws/chat/' + id + '?last_event=42'])
})

test('native anchor writes keep If-Match and return a stale version conflict without retrying', async () => {
  const anchors = '/api/chat/sessions/e596d591-ea48-4910-a3ed-34111a5dce71/anchors'
  const anchor = anchors + '/77c4a8ba-99e9-4606-acf4-fab997f7e408'
  for (const origin of ['tauri://localhost', 'http://tauri.localhost']) {
    const seen = []
    const { window } = load(async (command, { request }) => {
      assert.equal(command, 'po_request')
      const headers = new Headers(request.headers)
      seen.push([request.method, request.path, headers.get('if-match')])
      assert.equal(headers.has('x-extra'), false)
      return { status: 409, headers: [['etag', '"9"']], body: '{"current":{"version":9,"anchors":[]}}' }
    }, origin + '/index.html')
    for (const [method, path, version] of [
      ['POST', anchors, '"0"'], ['PATCH', anchor, '"7"'], ['DELETE', anchor, '"8"'],
    ]) {
      const response = await window.fetch(origin + path, {
        method, headers: { 'If-Match': version, 'X-Extra': 'ignored' },
      })
      assert.equal(response.status, 409)
      assert.equal(response.headers.get('etag'), '"9"')
      assert.deepEqual(await response.json(), { current: { version: 9, anchors: [] } })
    }
    assert.deepEqual(seen, [
      ['POST', anchors, '"0"'], ['PATCH', anchor, '"7"'], ['DELETE', anchor, '"8"'],
    ])
  }
})
