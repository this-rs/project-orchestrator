// Only in the isolated desktop package. The browser build uses its ordinary
// network transport and contains no Tauri bindings.
(() => {
  'use strict'
  const { host, protocol, pathname } = location
  const local = (protocol === 'tauri:' && host === 'localhost') ||
    (['http:', 'https:'].includes(protocol) && host === 'tauri.localhost')
  const bridge = window.__TAURI__?.core
  if (!local || typeof bridge?.invoke !== 'function' || typeof bridge.Channel !== 'function') return
  const { invoke, Channel } = bridge
  // The Settings page asks only when opened by a local administrator.
  // No storage writes and no HTTP fallback for local profile information.
  Object.defineProperty(window, '__PO_DESKTOP_PREFERENCES__', {
    value: async () => JSON.stringify((await invoke('po_transport')).preferences)
  })
  if (['/', '/index.html', '/next/index.html'].includes(pathname)) {
    history.replaceState(null, '', '/next/' + location.search + location.hash)
  }
  const network = window.fetch.bind(window)
  const base64 = bytes => {
    let text = ''
    for (let n = 0; n < bytes.length; n += 16384) {
      text += String.fromCharCode(...bytes.subarray(n, n + 16384))
    }
    return btoa(text)
  }

  window.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : input, location.href)
    const target = url.pathname
    if (url.protocol !== protocol || url.host !== host ||
        !(target.startsWith('/api/') || target.startsWith('/auth/') ||
          target === '/health' || target === '/next/po-mode.json')) {
      return network(input, init)
    }
    const source = new Request(input, init)
    const { method, signal } = source
    const request = {
      method, path: target + url.search,
      headers: [...source.headers].filter(([key]) =>
        ['authorization', 'content-type', 'accept', 'accept-language', 'if-match'].includes(key))
    }
    if (signal.aborted) throw signal.reason
    if (method !== 'GET' && method !== 'HEAD') {
      if (source.headers.get('content-type')?.startsWith('application/json')) {
        request.body = await source.text()
      } else {
        request.bodyBase64 = base64(new Uint8Array(await source.arrayBuffer()))
      }
    }
    if (signal.aborted) throw signal.reason
    const reply = await invoke('po_request', { request })
    if (signal.aborted) throw signal.reason
    const content = reply.bodyBase64 == null ? reply.body :
      Uint8Array.from(atob(reply.bodyBase64), c => c.charCodeAt(0))
    const empty = method === 'HEAD' || [204, 205, 304].includes(reply.status)
    return new Response(empty ? null : content, { status: reply.status, headers: reply.headers })
  }

  // The two streams that the screens listen to: what changes, and one conversation.
  const streams = /^\/ws\/(events|chat\/[0-9a-f-]{36})$/i

  // po_ws_open can deliver frames to its Channel before resolving the ID.
  // Emit 'open' only when send("ready") can use that ID, then drain in order.
  class Events extends EventTarget {
    static CONNECTING = 0
    static OPEN = 1
    static CLOSING = 2
    static CLOSED = 3
    readyState = Events.CONNECTING

    constructor(address) {
      super()
      const url = new URL(address)
      if (url.host !== host || !streams.test(url.pathname) || !['ws:', 'wss:'].includes(url.protocol)) {
        throw new TypeError('Expected a local PO stream')
      }
      const pending = []
      const onEvent = new Channel()
      onEvent.onmessage = event => {
        if (this.id == null) pending.push(event)
        else this.receive(event)
      }
      invoke('po_ws_open', { path: url.pathname + url.search, onEvent }).then(id => {
        this.id = id
        if (this.readyState === Events.CLOSING) return this.release()
        pending.forEach(event => this.receive(event))
      }).catch(() => this.finish())
    }

    receive(frame) {
      if (this.readyState >= Events.CLOSING) return
      if (frame.event === 'open') {
        this.readyState = Events.OPEN
        this.onopen?.(new Event('open'))
      } else if (frame.event === 'text') {
        this.onmessage?.(new MessageEvent('message', { data: frame.data }))
      } else if (frame.event === 'close') {
        this.finish()
      }
    }

    send(data) {
      if (this.readyState !== Events.OPEN || typeof data !== 'string') {
        throw new TypeError('The event stream is not ready for text')
      }
      invoke('po_ws_send', { id: this.id, data }).catch(() => this.close())
    }

    finish() {
      if (this.readyState === Events.CLOSED) return
      this.readyState = Events.CLOSED
      this.onclose?.(new Event('close'))
    }

    release() {
      invoke('po_ws_close', { id: this.id }).catch(() => {}).finally(() => this.finish())
    }

    close() {
      if (this.readyState >= Events.CLOSING) return
      this.readyState = Events.CLOSING
      if (this.id != null) this.release()
    }
  }
  window.WebSocket = Events
})()
