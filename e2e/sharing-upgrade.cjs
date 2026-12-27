'use strict'
// Project policy, note consent and a local retraction receipt on test data.
// No remote peer or delivery service. Keep the project disabled throughout.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { basename, join } = require('node:path')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const {env} = process
const baseURL = env.PO_TEST_URL
const project = env.PO_TEST_PROJECT
const control = env.PO_TEST_CONTROL_PROJECT
assert.match(control, /^[a-f0-9-]{36}$/)
assert.notEqual(project, control)
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
assert(basename(env.TMPDIR).startsWith('po-ws-'))
const prefix = '/next/workspace/convergence'
const sharing = '/api/projects/ws-proof/sharing'
const policy = sharing + '/policy'
const far = '/api/projects/control/sharing/policy'
const note = id => '/api/notes/' + id
const errors = [], sent = [], writes = [], checks = []
const button = (root, name) => root.getByRole('button', { name, exact: true })
const dialog = page => page.locator('dialog[open]')
let mine, other, expected, untouched, receipt

async function session(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  const api = async (path, data) => {
    const response = await context.request.fetch(path, { headers, maxRedirects: 0, method: data ? 'POST' : 'GET', data })
    assert(response.ok(), path + ' gave ' + response.status())
    const body = await response.text()
    return body ? JSON.parse(body) : undefined
  }
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', req => {
    const url = new URL(req.url())
    if (url.pathname.startsWith('/api/') && req.method() !== 'GET') sent.push([req.method(), url.pathname])
  })
  return {context, page, api}
}

async function submit(page, method, path, body) {
  const form = dialog(page)
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method() === method && new URL(r.url()).pathname === path),
    button(form, 'Save').click()
  ])
  assert.equal(response.status(), 200)
  assert.deepEqual(response.request().postDataJSON(), body)
  writes.push({method,path,status:response.status()})
  await form.waitFor({state:'hidden'})
  return response.json()
}

async function configure({api, page}) {
  assert.equal((await api('/api/projects/control')).id, control)
  const make = async project_id => (await api('/api/notes', {project_id, note_type:'tip', content:'Same note'})).id
  mine = await make(project)
  other = await make(control)
  assert(mine && other && mine !== other)
  untouched = await api(far)
  expected = await api(policy)
  assert.equal(expected.enabled, false)
  assert.equal(expected.mode, 'manual')
  const delta = {mode:'suggest', min_shareability_score:0.75, type_overrides:{ gotcha:'never' }}
  expected = {...expected,...delta}
  await page.goto(prefix + '/projects/ws-proof')
  await button(page, 'Project sharing').click()
  const form = dialog(page)
  const threshold = form.getByLabel('Minimum score from 0 to 1', {exact:true})
  await threshold.fill('2')
  await button(form, 'Save').click()
  await form.locator('[role=alert]').waitFor()
  assert.deepEqual(sent, [])
  await threshold.fill('0.75')
  await form.getByLabel('Approval mode', {exact:true}).selectOption('suggest')
  await form.getByLabel('Gotcha', {exact:true}).selectOption('never')
  assert.deepEqual(await submit(page,'PUT',policy,delta), expected)
}

async function openNote(page, before) {
  await page.goto(prefix + '/notes/' + mine)
  await button(page,'Note sharing').click()
  const select = dialog(page).locator('select')
  assert.equal(await select.inputValue(), before)
  return select
}

// Open the editor before the workspace identifies the owning project. Only
// delay the real request. Its response must extend the choices in place.
async function openForRetraction(page) {
  const projects = '**/api/workspaces/convergence/projects'
  let resume
  const gate = new Promise(resolve => { resume = resolve })
  await page.route(projects, async route => {
    await gate
    await route.continue()
  })
  const retract = 'option[value="retract"]'
  let select
  try {
    const [, editor] = await Promise.all([
      page.waitForRequest(projects),
      openNote(page, 'explicit_allow')
    ])
    select = editor
    assert.equal(await select.locator(retract).count(), 0)
    await select.selectOption('explicit_deny')
  } finally {
    resume()
  }
  await select.locator(retract).waitFor({state:'attached'})
  await page.unroute(projects)
  assert.equal(await select.inputValue(), 'explicit_deny', 'late projects erased the unsaved choice')
  return select
}

async function check({api}, consent) {
  const members = await api('/api/workspaces/convergence/projects')
  assert.deepEqual(members.map(p => p.id).sort(), [project, control].sort())
  assert.deepEqual(await api(policy), expected)
  assert.deepEqual(await api(far), untouched)
  assert.equal((await api(note(mine))).sharing_consent, consent)
  assert.equal((await api(note(other))).sharing_consent, 'not_set')
  const events = await api(sharing + '/history')
  const marks = await api(sharing + '/tombstones')
  for (const resource of ['history', 'tombstones']) {
    assert.deepEqual(await api('/api/projects/control/sharing/' + resource), [])
  }
  const count = consent === 'explicit_deny' ? 1 : 0
  assert.deepEqual([events.length,marks.length],[count,count])
  if (count) {
    const hash = 'note:' + mine
    assert.deepEqual(receipt, {retracted:true,content_hash:hash,tombstone_persisted:true,event_recorded:true})
    assert.equal(events[0].action,'retracted')
    assert.equal(events[0].project_id,project)
    assert.equal(events[0].reason,'Withdraw test')
    assert.equal(events[0].consent,consent)
    assert.equal(events[0].content_hash,hash)
    assert.equal(marks[0].content_hash,hash)
    assert.equal(marks[0].issuer_did,events[0].source_did)
    assert.equal(marks[0].verified,true)
    assert.equal(marks[0].legacy,false)
  }
  checks.push({consent,events:count})
}

async function run(browser) {
  for (const phase of ['allow','retract','reopen']) {
    if (phase !== 'allow') await restart(env.PO_TEST_RESTART,[],{timeout:190000})
    const client = await session(browser)
    const {page} = client
    if (phase === 'allow') {
      await configure(client)
      await check(client, 'not_set')
      const select = await openNote(page, 'not_set')
      await select.selectOption('explicit_allow')
      await submit(page,'PUT',note(mine)+'/sharing/consent',{consent:'explicit_allow'})
      await check(client, 'explicit_allow')
    } else if (phase === 'retract') {
      await check(client, 'explicit_allow')
      const select = await openForRetraction(page)
      await select.selectOption('retract')
      await dialog(page).locator('input').fill('Withdraw test')
      receipt = await submit(page,'POST',sharing+'/retract',{note_id:mine, reason:'Withdraw test'})
      await check(client, 'explicit_deny')
    } else {
      await check(client, 'explicit_deny')
      await openNote(page, 'explicit_deny')
      await button(dialog(page), 'Save').click()
      await dialog(page).waitFor({state:'hidden'})
    }
    await client.context.close()
    assert.deepEqual(errors, [])
  }
  assert.deepEqual(sent,writes.map(w => [w.method,w.path]))
  assert.equal(writes.length,3)
  console.log(JSON.stringify({ client:'leptos',writes,checks,restarts:2 }))
}

chromium.launch({headless:true,executablePath:env.PO_CHROMIUM}).then(async browser => {
  try { await run(browser) } finally { await browser.close() }
}).catch(e => { console.error(e);process.exitCode=1 })
