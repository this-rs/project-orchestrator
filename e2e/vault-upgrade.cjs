'use strict'
// Only the disposable HOME and loopback server owned by e2e/launch.py.
// The Leptos view intentionally exposes metadata, refresh and lock only.
// Fixture writes use the management API. No agent, provider or secret read.
const { randomUUID } = require('node:crypto')
const { lstatSync, readFileSync } = require('node:fs')
const { basename, join } = require('node:path')
const { isDeepStrictEqual, promisify } = require('node:util')
const restart = promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const endpoint = '/api/vault'
const name = 'temporary-item'
const item = '/secrets/' + name
const phases = ['create', 'reopen', 'verify deletion']
let phase = 'isolation checks'
let step = 'startup'

function requireThat(ok) {
  // Never attach bodies, headers, DOM snapshots or raw Playwright errors.
  if (!ok) throw new Error('check failed')
}

function isolated() {
  requireThat(env.PO_ISOLATED_OBRAIN === '1' && env.PO_LEPTOS_ONLY === '1')
  requireThat(/^http:\/\/127\.0\.0\.1:\d+$/.test(baseURL))
  requireThat(env.PO_TEST_WORKSPACE === 'convergence' && env.PO_TEST_PROJECT)
  requireThat(env.PO_TEST_EMAIL && env.PO_TEST_PASSWORD)
  requireThat(basename(env.TMPDIR).startsWith('po-ws-'))
  requireThat(env.PO_TEST_RESTART === join(env.TMPDIR, 'restart'))
  requireThat(lstatSync(join(env.TMPDIR, 'home')).isDirectory())
  for (const file of ['restart', 'base/po-obrain-base', 'base/substrate.meta', 'po.log']) {
    requireThat(lstatSync(join(env.TMPDIR, file)).isFile())
  }
}

// Only compare the observed method, phase and origin. Never print a raw
// request, response, path, ID, marker, or the exception from a failed check.
function checkedWrites(observed) {
  requireThat(isDeepStrictEqual(observed, [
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
  ]))
  return {
    browser: { metadata: true, refresh: true, locks: 2 },
    apiFixture: { created: true, replaced: true, grantCreated: true, grantMinutes: 10,
      grantRevoked: true, deleted: true },
    agentRequests: 0,
    w089: { browser: [], fixture: ['putSecret', 'createGrant', 'deleteSecret'], missing: ['answer'] }
  }
}

async function qualify(browser) {
  const passphrase = randomUUID() + randomUUID()
  const scope = { kind: 'session', value: randomUUID() } // no such session, no consumer
  const selector = { kind: 'names', names: [name] }
  const markers = [passphrase, env.PO_TEST_PASSWORD]
  const clean = text => requireThat(markers.every(value => !text.includes(value)))
  const checkLogs = () => clean(readFileSync(join(env.TMPDIR, 'po.log'), 'utf8'))
  let kept, grant
  const writes = []

  for (const stage of phases) {
    phase = stage
    if (stage !== 'create') {
      step = 'restart'
      await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
      isolated()
    }
    step = 'new session'
    const context = await browser.newContext({ baseURL, locale: 'en-US' })
    const login = await context.request.post('/auth/login', {
      data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
    })
    requireThat(login.ok())
    const { token } = await login.json()
    requireThat(token)
    const headers = { Authorization: 'Bearer ' + token }
    const projects = await context.request.get('/api/workspaces/convergence/projects', { headers, maxRedirects: 0 })
    requireThat(projects.ok() && isDeepStrictEqual((await projects.json()).map(p => p.id), [env.PO_TEST_PROJECT]))

    async function manage(method, path, status, data, proof) {
      const response = await context.request.fetch(endpoint + path, {
        method, data, maxRedirects: 0, timeout: 60000,
        headers: proof ? { ...headers, 'x-vault-proof': proof } : headers
      })
      requireThat(response.status() === status)
      if (method === 'GET') {
        requireThat(path === '')
      } else {
        const route = grant && path === '/grants/' + grant.id ? '/grants/:id' : path
        writes.push(stage + ' fixture ' + method + ' ' + route)
      }
      if (status !== 204) return response.json()
    }

    async function open(initialize = false) {
      const result = await manage('POST', initialize ? '/init' : '/unlock', initialize ? 201 : 200,
        { passphrase, minutes: 10 })
      requireThat(result.unlock_proof && result.unlocked_until)
      markers.push(result.unlock_proof)
      return result.unlock_proof
    }

    async function put(description, proof) {
      const value = randomUUID()
      markers.push(value)
      await manage('PUT', item, 204, { value, description }, proof)
    }

    async function checkState(description, unlocked, initialized = true) {
      const status = await manage('GET', '', 200)
      clean(JSON.stringify(status))
      requireThat(status.unavailable === null && status.initialized === initialized)
      requireThat(unlocked ? Number.isFinite(Date.parse(status.unlocked_until)) : status.unlocked_until === null)
      requireThat(isDeepStrictEqual(status.grants, grant ? [grant] : []) && status.requests.length === 0)
      requireThat(status.secret_count === (description ? 1 : 0) && status.secrets.length === status.secret_count)
      if (!description) return
      const row = status.secrets[0]
      requireThat(isDeepStrictEqual(Object.keys(row).sort(), ['created_at', 'description', 'name', 'updated_at']))
      requireThat(row.name === name && row.description === description && Number.isFinite(Date.parse(row.created_at)))
      return row
    }

    const page = await context.newPage()
    let pageFailed = false
    page.on('pageerror', () => { pageFailed = true })
    const path = r => new URL(r.url()).pathname
    page.on('request', r => {
      if (path(r).startsWith(endpoint)) {
        const route = path(r).slice(endpoint.length)
        if (r.method() !== 'GET' || route !== '') writes.push(stage + ' browser ' + r.method() + ' ' + route)
      }
      if (r.resourceType() === 'script' && !path(r).startsWith('/next/')) pageFailed = true
    })
    const main = page.locator('main.po-alone')
    const button = name => main.getByRole('button', { name, exact: true })
    async function view(action, description, unlocked) {
      step = 'browser ' + action
      const status = page.waitForResponse(r => r.request().method() === 'GET' && path(r) === endpoint)
      const pending = [status]
      if (action === 'Lock') pending.push(page.waitForResponse(r =>
        r.request().method() === 'POST' && path(r) === endpoint + '/lock'))
      pending.push(action === 'visit' ? page.goto('/vault') : button(action).click())
      const [response, lock] = await Promise.all(pending)
      requireThat(response.status() === 200 && path(page) === '/next/vault')
      if (action === 'Lock') requireThat(lock.status() === 204)
      clean(await response.text())
      await main.getByRole('heading', { name: 'Vault', exact: true, level: 1 }).waitFor()
      await main.getByText(unlocked ? /^Unlocked\s/ : /^Locked\s*$/).waitFor()
      await button('Refresh').waitFor()
      await button('Lock').waitFor({ state: unlocked ? 'visible' : 'detached' })
      const rows = main.locator('li.po-row')
      if (description) {
        await rows.getByText(name, { exact: true }).waitFor()
        await rows.getByText(description, { exact: true }).waitFor()
      } else {
        await main.getByText('No results', { exact: true }).waitFor()
      }
      requireThat(await rows.count() === (description ? 1 : 0))
      clean(await page.content())
    }

    const initial = 'Initial metadata', revised = 'Revised metadata'
    if (stage === 'create') {
      step = 'empty fixture'
      await checkState(null, false, false)
      await view('visit', null, false)
      step = 'seed temporary metadata and scope'
      const proof = await open(true)
      await put(initial, proof)
      grant = await manage('POST', '/grants', 201, { secrets: selector, scope, minutes: 10 }, proof)
      requireThat(grant.id && isDeepStrictEqual(grant.scope, scope) && isDeepStrictEqual(grant.secrets, selector))
      requireThat(Date.parse(grant.expires_at) - Date.parse(grant.created_at) === 600000)
      const first = await checkState(initial, true)
      await view('Refresh', initial, true)
      await view('Lock', initial, false)
      requireThat(isDeepStrictEqual(await checkState(initial, false), first))
      step = 'replace synthetic item'
      await put(revised, await open())
      kept = await checkState(revised, true)
      requireThat(kept.created_at === first.created_at && kept.updated_at !== first.updated_at)
      await view('Refresh', revised, true)
      // Restart while open. A new process must start locked.
    } else if (stage === 'reopen') {
      step = 'recovered metadata and scope'
      requireThat(isDeepStrictEqual(await checkState(revised, false), kept))
      await view('visit', revised, false)
      step = 'revoke and delete fixture'
      await manage('DELETE', '/grants/' + grant.id, 204)
      grant = undefined
      requireThat(isDeepStrictEqual(await checkState(revised, false), kept))
      await manage('DELETE', item, 204, undefined, await open())
      await checkState(null, true)
      await view('Refresh', null, true)
      await view('Lock', null, false)
    } else {
      step = 'empty after restart'
      await checkState(null, false)
      await view('visit', null, false)
    }
    await context.close()
    step = 'browser and disposable log checks'
    requireThat(!pageFailed)
    checkLogs()
  }
  console.log(JSON.stringify({ client: 'leptos', scope: 'disposable HOME', restarts: 2,
    ...checkedWrites(writes) }))
}

async function main() {
  isolated()
  const browser = await require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM })
  try { await qualify(browser) } finally { await browser.close() }
}
module.exports = { checkedWrites }
if (require.main === module) main().catch(() => {
  console.log('vault-upgrade failed at ' + phase + ' / ' + step)
  process.exitCode = 1
})
