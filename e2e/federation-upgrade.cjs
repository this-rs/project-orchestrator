'use strict'
// launch.py only. The MCP peer accepts discovery on loopback and has no tools.
// A new server name after restart distinguishes a live handshake from a saved row.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { createServer } = require('node:http')
const { once } = require('node:events')
const { setTimeout: delay } = require('node:timers/promises')
const { basename, join } = require('node:path')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const {env} = process
const baseURL = env.PO_TEST_URL
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
assert(basename(env.TMPDIR).startsWith('po-ws-'))
const screen = '/next/workspace/convergence/mcp-federation'
const servers = '/api/mcp-federation/servers'
const id = 'local-proof', name = 'Local fixture'
const one = servers + '/' + id
const handshake = ['initialize','notifications/initialized','tools/list']
const requests = [], writes = [], errors = []
const button = (root, name) => root.getByRole('button', {name,exact:true})
const registration = origin => ({server_id:id,display_name:name,transport:'streamable_http',url:origin+'/mcp'})
let identity = 'first'

const peer = createServer(async (req,res) => {
  try {
    assert.equal(req.socket.remoteAddress, '127.0.0.1')
    assert.equal(req.method, 'POST')
    assert.equal(req.url, '/mcp')
    assert(!req.headers.authorization && !req.headers.cookie)
    let text = ''
    for await (const chunk of req) text += chunk
    const rpc = JSON.parse(text)
    assert.equal(rpc.jsonrpc, '2.0')
    assert.equal(rpc.method, handshake[requests.length % handshake.length])
    requests.push(rpc.method)
    if (rpc.method === 'notifications/initialized') {
      res.writeHead(202).end()
      return
    }
    const result = rpc.method === 'initialize'
      ? {protocolVersion:'2025-03-26',capabilities:{},serverInfo:{name:identity}}
      : {tools:[]}
    res.writeHead(200, {'Content-Type':'application/json'})
    res.end(JSON.stringify({jsonrpc:'2.0', id:rpc.id, result}))
  } catch {
    errors.push('unexpected MCP request')
    res.writeHead(400).end()
  }
})

async function session(browser) {
  const context = await browser.newContext({baseURL,locale:'en-US'})
  const login = await context.request.post('/auth/login', {
    data:{email:env.PO_TEST_EMAIL,password:env.PO_TEST_PASSWORD},maxRedirects:0
  })
  assert(login.ok())
  const headers = {Authorization:'Bearer ' + (await login.json()).token}
  const api = async (path, method='GET') => {
    const response = await context.request.fetch(path,{method,headers,maxRedirects:0})
    assert.equal(response.status(),200,path)
    return response.json()
  }
  const page = await context.newPage()
  page.on('pageerror', () => errors.push('page error'))
  await page.route(/^https?:/, route => {
    const request = route.request()
    const {origin,pathname} = new URL(request.url())
    if (origin !== baseURL) {
      errors.push('browser contacted another origin')
      return route.abort()
    }
    if (pathname.startsWith('/api/') && request.method() !== 'GET') {
      writes.push([request.method(),pathname])
      // Reject any unreviewed destination or extra field before PO sees it.
      try {
        assert.deepEqual(writes,[['POST',servers]])
        assert.deepEqual(request.postDataJSON(),registration('http://127.0.0.1:'+peer.address().port))
      } catch {
        errors.push('unexpected MCP declaration')
        return route.abort()
      }
    }
    return route.continue()
  })
  return {context,page,api}
}

function verify(summary) {
  assert.equal(summary.id,id)
  assert.equal(summary.display_name,name)
  assert.equal(summary.transport_type,'streamable_http')
  assert.equal(summary.status,'connected')
  assert.equal(summary.tool_count,0)
  assert.equal(summary.stats.call_count,0)
  assert.equal(summary.server_name,identity)
}

async function visible({api,page}) {
  const item = await api(one)
  verify(item)
  assert.deepEqual(await api(servers),[item])
  assert.deepEqual(await api(one+'/tools'),[])
  const row = page.locator('.po-row').filter({has:page.getByText(name,{exact:true})})
  await row.getByText('streamable_http · connected · 0 Tools',{exact:true}).waitFor()
}

async function register(client,origin) {
  const {api,page} = client
  assert.deepEqual(await api(servers),[])
  await page.goto(screen)
  await button(page,'Add MCP server').click()
  const form = page.locator('dialog[open]')
  const field = name => form.getByLabel(name,{exact:true})
  const agree = form.getByRole('checkbox')
  const connect = button(form,'Connect')
  await field('Server ID').fill(id)
  await field('Name').fill(name)
  assert.equal(await form.locator('input').count(),3)
  for (const bad of [origin+'/path',origin+'?extra=1','http://example.invalid']) {
    await field('Server origin').fill(bad)
    await connect.click()
    await form.getByRole('alert').filter({hasText:'Enter an HTTPS origin'}).waitFor()
    assert.equal(await agree.count(),0)
  }
  await field('Server origin').fill(origin)
  await form.getByText(origin+'/mcp',{exact:true}).waitFor()
  await agree.check()
  await field('Name').fill('Edited')
  assert.equal(await agree.isChecked(),false)
  await field('Name').fill(name)
  await connect.click()
  await form.getByRole('alert').filter({hasText:'I trust this origin'}).waitFor()
  assert.deepEqual(writes,[])
  assert.deepEqual(requests,[])
  await agree.check()
  const [response] = await Promise.all([
    page.waitForResponse(r => r.url() === baseURL+servers && r.request().method()==='POST'),
    connect.click()
  ])
  assert.equal(response.status(),201)
  assert.deepEqual(response.request().postDataJSON(),registration(origin))
  verify(await response.json())
  await form.waitFor({state:'hidden'})
  await visible(client)
  assert.deepEqual(requests,handshake)
}

async function run(browser,origin) {
  const first = await session(browser)
  await register(first,origin)
  await first.context.close()
  identity = 'reopened'
  await restart(env.PO_TEST_RESTART,[],{timeout:190000})
  const second = await session(browser)
  // Startup restoration is asynchronous. A disconnected summary alone
  // would only establish that PO remembered the declaration.
  const deadline = Date.now()+60000
  while ((await second.api(one)).status !== 'connected') {
    assert(Date.now()<deadline,'the saved MCP peer was not restored')
    await delay(150)
  }
  await second.page.goto(screen)
  await visible(second)
  await button(second.page,'Add MCP server').click()
  const form = second.page.locator('dialog[open]')
  await form.getByLabel('Server ID',{exact:true}).fill(id)
  await form.getByLabel('Server origin',{exact:true}).fill(origin)
  await form.getByRole('checkbox').check()
  await button(form,'Connect').click()
  await form.getByRole('alert').filter({hasText:'already registered'}).waitFor()
  assert.deepEqual(requests,[...handshake,...handshake])
  verify(await second.api(one))
  // Only the harness deletes its own declaration.
  assert.equal((await second.api(one,'DELETE')).success,true)
  assert.deepEqual(await second.api(servers),[])
  await second.context.close()
  await restart(env.PO_TEST_RESTART,[],{timeout:190000})
  const last = await session(browser)
  assert.deepEqual(await last.api(servers),[])
  await last.page.goto(screen)
  await last.page.getByText('No results',{exact:true}).waitFor()
  assert.equal(await last.page.getByText(name,{exact:true}).count(),0)
  await last.context.close()
  assert.deepEqual(errors,[])
  assert.deepEqual(requests,[...handshake,...handshake])
  assert.deepEqual(writes,[['POST',servers]])
  console.log(JSON.stringify({client:'leptos',writes:[{method:'POST',path:servers,status:201}],
    restarts:2,handshakes:2,toolCalls:0,removed:true}))
}

async function main() {
  peer.listen(0,'127.0.0.1')
  await once(peer,'listening')
  try {
    const browser = await chromium.launch({headless:true,executablePath:env.PO_CHROMIUM})
    try { await run(browser,'http://127.0.0.1:'+peer.address().port) } finally { await browser.close() }
  } finally {
    peer.close()
    peer.closeAllConnections()
  }
}
main().catch(e => { console.error(e);process.exitCode=1 })
