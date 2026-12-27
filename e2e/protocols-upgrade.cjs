'use strict'
// Historical calls 35 and 36. Simulate never executes a protocol or a skill.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { dirname } = require('node:path')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.equal(dirname(env.PO_TEST_RESTART), env.TMPDIR)
assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
const path = '/api/protocols'
const project = env.PO_TEST_PROJECT
const name = 'Approval fixture'
const description = 'Review the change'
const axes = ['phase', 'structure', 'domain', 'resource', 'lifecycle']
const vector = n => Object.fromEntries(axes.map(key => [key, n]))
const route = '/workspace/convergence/protocols/manage'
const button = (root, name) => root.getByRole('button', { name, exact: true })
const posted = [], observed = [], errors = [], reads = []
const urlPath = r => new URL(r.url()).pathname
const row = page => page.locator('.po-page li.po-row').filter({ hasText: name })
const dialog = page => page.locator('dialog[open]')
const ranges = form => form.locator('input[type=range]')

async function open(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert.equal(login.status(), 200)
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  const get = async endpoint => {
    const response = await context.request.get(endpoint, { headers, maxRedirects: 0 })
    assert.equal(response.status(), 200, endpoint)
    return response.json()
  }
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    if (r.resourceType() === 'script' && !urlPath(r).startsWith('/next/')) errors.push(urlPath(r))
    if (urlPath(r).startsWith('/api/') && r.method() !== 'GET') observed.push([r.method(), urlPath(r)])
  })
  await page.goto(route)
  assert.equal(urlPath(page), '/next' + route)
  await page.locator('.po-page').getByLabel('Project', { exact: true }).selectOption(project)
  return { page, context, get }
}

async function submit(page, endpoint, expected, status) {
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method() === 'POST' && urlPath(r) === path + endpoint),
    dialog(page).locator('button[type=submit]').click()
  ])
  assert.equal(response.status(), status, endpoint)
  assert.deepEqual(response.request().postDataJSON(), expected)
  posted.push({ path: path + endpoint, status })
  return response.json()
}

async function compose(page) {
  await button(page, 'Compose').click()
  const form = dialog(page)
  await form.locator('input').first().fill(name)
  await form.locator('textarea').fill(description)
  const save = form.locator('button[type=submit]')
  await save.click()
  await form.locator('[role=alert]').waitFor()
  assert.equal(observed.length, 0)
  const cards = form.locator('.po-card.po-form')
  const states = [{ name: 'ready', state_type: 'start' }, { name: 'done', state_type: 'terminal' }]
  for (const [i, state] of states.entries()) {
    await button(form, 'Add State').click()
    await cards.nth(i).locator('input').first().fill(state.name)
  }
  await button(form, 'Add Transition').click()
  const edge = cards.nth(2)
  await edge.locator('select').first().selectOption({ label: 'ready' })
  await edge.locator('select').last().selectOption({ label: 'done' })
  await edge.locator('input').first().fill('accept')
  await form.locator('input[type=checkbox]').check()
  for (let i = 0; i < axes.length; i++) await ranges(form).nth(i).press('End')
  const result = await submit(page, '/compose', {
    project_id: project, name, description, category: 'business', notes: [], states,
    transitions: [{ from_state: 'ready', to_state: 'done', trigger: 'accept' }],
    relevance_vector: vector(1)
  }, 201)
  assert.deepEqual([result.states_created, result.transitions_created, result.notes_linked], [2, 1, 0])
  assert(result.protocol_id && result.skill_id)
  await form.waitFor({ state: 'hidden' })
  return result
}

async function verify({ page, get }, ids) {
  const p = await get(path + '/' + ids.protocol_id)
  assert.deepEqual([p.id, p.skill_id, p.project_id, p.name, p.description, p.protocol_category],
    [ids.protocol_id, ids.skill_id, project, name, description, 'business'])
  assert.deepEqual(p.relevance_vector, vector(1))
  assert.equal(p.states.length, 2)
  const start = p.states.find(s => s.name === 'ready')
  const end = p.states.find(s => s.name === 'done')
  assert(start.id && end.id && start.id !== end.id)
  assert.deepEqual([start.state_type, end.state_type, p.entry_state, p.terminal_states],
    ['start', 'terminal', start.id, [end.id]])
  assert.deepEqual(p.transitions.map(t => [t.from_state, t.to_state, t.trigger]),
    [[start.id, end.id, 'accept']])
  assert.deepEqual((await get('/api/skills/' + ids.skill_id + '/members')).notes, [])
  await row(page).getByText(description, { exact: true }).waitFor()
  assert.equal(await row(page).count(), 1)
  const snapshot = [p.id, p.skill_id, start.id, end.id, p.transitions[0].id]
  if (reads.length) assert.deepEqual(snapshot, reads[0])
  reads.push(snapshot)
}

async function simulate(page, ids) {
  await row(page).locator('button.po-row-menu').click()
  await page.getByRole('menuitem', { name: 'Test Activation', exact: true }).click()
  const form = dialog(page)
  const output = form.locator('p[role=status]')
  for (const score of [1, 0]) {
    if (score === 0) {
      for (let i = 0; i < axes.length; i++) await ranges(form).nth(i).press('Home')
      await output.waitFor({ state: 'hidden' })
    }
    const result = await submit(page, '/simulate', { protocol_id: ids.protocol_id, context: vector(score) }, 200)
    assert.deepEqual(result.context_used, vector(score))
    assert(Math.abs(result.score - score) < 1e-8)
    assert.equal(result.would_activate, Boolean(score))
    assert.equal(result.dimensions.length, 5)
    assert(result.explanation)
    await output.waitFor()
    const rendered = await output.innerText()
    assert(rendered.includes(result.explanation))
    assert(rendered.includes(score ? 'Would activate' : 'Would NOT activate'))
    posted.at(-1).score = result.score
  }
  await page.keyboard.press('Escape')
  await form.waitFor({ state: 'hidden' })
}

async function main(browser) {
  let ids
  for (const phase of ['compose', 'simulate', 'reopen']) {
    if (ids) await restart(env.PO_TEST_RESTART,[],{timeout:190000})
    const client = await open(browser)
    if (!ids) ids = await compose(client.page)
    await verify(client, ids)
    if (phase === 'simulate') {
      await simulate(client.page, ids)
      await verify(client, ids)
    }
    await client.context.close()
    assert.deepEqual(errors, [])
  }
  assert.deepEqual(observed, posted.map(r => ['POST', r.path]))
  assert.equal(posted.length, 3)
  console.log(JSON.stringify({ client: 'leptos', posted, reads, restarts:2 }))
}

chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM || undefined }).then(async browser => {
  try { await main(browser) } finally { await browser.close() }
}).catch(e => { console.error(e); process.exitCode = 1 })
