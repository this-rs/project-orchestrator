// Run with node e2e/firstboot.cjs [path/to/orchestrator] [path/to/dist/next].
// No installed configuration, database or external provider is used.
const assert = require('node:assert/strict')
const { spawn } = require('node:child_process')
const { once } = require('node:events')
const fs = require('node:fs/promises')
const { createServer } = require('node:net')
const { tmpdir } = require('node:os')
const { dirname, join, resolve } = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const { chromium } = require('playwright')

const binary = resolve(process.argv[2] || 'target/debug/orchestrator')
const launcher = join(dirname(binary), 'serve-leptos')
const next = resolve(process.argv[3] || 'dist/next')
const host = '127.0.0.1'

async function start(work, mode, check) {
  const local = createServer().listen(0, host)
  await once(local, 'listening')
  const { port } = local.address()
  await new Promise(resolve => local.close(resolve))
  const baseURL = 'http://' + host + ':' + port
  const packaged = mode === 'packaged'
  const args = ['--port', String(port)]
  if (!packaged) args.unshift('serve')
  // Dispatch the same old and new paths through four fresh processes. Make
  // the CLI choices disagree with the defaults to catch lost overrides.
  const fresh = mode === 'automatic'
  const forced = mode === 'forced'
  if (forced) args.push('--leptos-only', '--frontend-path', join(work, 'web'))
  if (mode === 'disabled') args.push('--no-frontend')
  const config = [
    'setup_completed: false', 'server:', '  bind_addr: "127.0.0.1"',
    '  serve_frontend: ' + !(forced || packaged),
    '  frontend_path: ' + (forced ? './unused' : './web'), ''
  ].join('\n')
  const yaml = join(work, 'config.yaml')
  if (!fresh) await fs.writeFile(yaml, config)
  const server = spawn(packaged ? launcher : binary, args, {
    cwd: work, stdio: ['ignore', 'pipe', 'pipe'],
    env: { PATH: process.env.PATH, HOME: work, TMPDIR: work, SERVER_BIND_ADDR: host,
      ...(packaged ? { FRONTEND_PATH: './web' } : {}),
      STORAGE_BACKEND: 'obrain', STORAGE_OBRAIN_PATH: join(work, 'base'),
      STORAGE_OBRAIN_CREATE: '0', EMBEDDING_PROVIDER: 'disabled', PO_UPDATE_CHECK: 'off' }
  })
  let log = ''
  for (const stream of [server.stdout, server.stderr]) stream.on('data', b => { log += b })
  const closed = once(server, 'close')
  try {
    await once(server, 'spawn')
    const deadline = Date.now() + 30000
    while (true) {
      assert(server.exitCode === null && server.signalCode === null && Date.now() < deadline,
        mode + ' startup failed\n' + log)
      try {
        const response = await fetch(baseURL + '/health', { signal: AbortSignal.timeout(1000) })
        if (response.ok && (await response.json()).status === 'ok') break
      } catch { /* the listener is still starting */ }
      await delay(100)
    }
    const status = await fetch(baseURL + '/api/setup-status')
    assert.deepEqual(await status.json(), { configured: false })
    await check(baseURL)
    if (fresh) await assert.rejects(fs.access(yaml), { code: 'ENOENT' })
    else assert.equal(await fs.readFile(yaml, 'utf8'), config)
    assert(!(await fs.readdir(work)).includes('base'))
  } finally {
    server.kill('SIGTERM')
    const timer = setTimeout(() => server.kill('SIGKILL'), 10000)
    try { await closed } finally { clearTimeout(timer) }
  }
}

async function screen(browser, baseURL, path) {
  const context = await browser.newContext({ baseURL, locale: 'en-US', serviceWorkers: 'block' })
  try {
    const page = await context.newPage()
    page.setDefaultTimeout(120000)
    const errors = [], statuses = []
    page.on('pageerror', e => errors.push(e.message))
    page.on('websocket', ws => errors.push(ws.url()))
    await page.route('**/*', route => {
      const req = route.request()
      const url = new URL(req.url())
      // First boot must never start sign-in, a callback exchange or workspace reads.
      if (url.origin !== baseURL || req.method() !== 'GET' ||
          (/^\/(auth|api)\//.test(url.pathname) && url.pathname !== '/api/setup-status')) {
        errors.push(req.method() + ' ' + url.pathname)
        return route.abort()
      }
      if (url.pathname === '/api/setup-status') statuses.push(url.pathname)
      return route.continue()
    })
    await page.goto(path)
    assert.equal(new URL(page.url()).pathname, '/next/')
    const heading = page.getByRole('heading', { name: 'Server setup required', exact: true })
    await heading.waitFor()
    await page.getByText('config.yaml', { exact: false }).waitFor()
    assert.equal(await page.locator('form, input').count(), 0)
    const retry = page.waitForResponse(r => r.url() === baseURL + '/api/setup-status')
    await page.getByRole('button').click()
    assert.deepEqual(await (await retry).json(), { configured: false })
    await heading.waitFor()
    assert.equal(statuses.length, 2)
    assert.deepEqual(errors, [])
    assert.equal((await fetch(baseURL + '/api/workspaces')).status, 404)
  } finally { await context.close() }
}

async function main() {
  await fs.access(binary)
  await fs.access(join(next, 'index.html'))
  const browser = await chromium.launch({ executablePath: process.env.PO_CHROMIUM || undefined })
  const work = await fs.mkdtemp(join(tmpdir(), 'po-firstboot-'))
  try {
    await fs.writeFile(join(work, '.env'), '')
    const web = join(work, 'web')
    const dist = join(work, 'dist')
    await fs.mkdir(dist)
    await fs.symlink(next, join(dist, 'next'))
    await start(work, 'automatic', url => screen(browser, url, '/'))
    await fs.rename(dist, web)
    // A sentinel is enough to observe entry-point selection in a mixed directory.
    await fs.writeFile(join(web, 'index.html'), 'legacy shell')
    await start(work, 'forced', url => screen(browser, url, '/setup'))
    await start(work, 'mixed', async url => {
      assert.equal(await (await fetch(url + '/setup')).text(), 'legacy shell')
      assert.equal(await (await fetch(url + '/next/')).text(), await fs.readFile(join(next, 'index.html'), 'utf8'))
    })
    await start(work, 'disabled', async url => {
      for (const path of ['/', '/setup', '/next/', '/next/po-mode.json']) {
        assert.equal((await fetch(url + path)).status, 404, path)
      }
    })
    const checked = ['automatic', 'forced', 'mixed', 'disabled']
    if ((await fs.readdir(dirname(binary))).includes('serve-leptos')) {
      // The service still runs from the old working directory. Both its YAML
      // and environment reference a complete, stale distribution.
      await fs.unlink(join(web, 'next'))
      await fs.mkdir(join(web, 'next'))
      await fs.writeFile(join(web, 'next/index.html'), 'old Leptos shell')
      await fs.mkdir(join(web, 'assets'))
      await fs.writeFile(join(web, 'assets/index-old.js'), 'old SPA')
      await start(work, 'packaged', async url => {
        await screen(browser, url, '/setup')
        assert.equal((await fetch(url + '/assets/index-old.js')).status, 404)
        assert.equal(await (await fetch(url + '/next/')).text(), await fs.readFile(join(next, 'index.html'), 'utf8'))
      })
      assert.equal(await fs.readFile(join(web, 'index.html'), 'utf8'), 'legacy shell')
      checked.push('packaged')
    }
    console.log(JSON.stringify({ setup: false, browser: browser.version(), checked }))
  } finally {
    await browser.close()
    await fs.rm(work, { recursive: true, force: true })
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
