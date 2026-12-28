'use strict'
// python3 e2e/launch.py --leptos-only node e2e/rfc-upgrade.cjs
// #72–73. Create and amend proposals exclusively through the Leptos UI.
// Check their underlying notes before the RFC API can repair lifecycle tags.
const assert = require('node:assert/strict')
const { join, basename } = require('node:path')
const { promisify } = require('node:util')
const restart = promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const endpoint = '/api/rfcs'
const workspace = 'rfc-proof'
const route = '/workspace/' + workspace + '/rfcs'
const requests = [], writes = [], reads = [], errors = []
const draft = (title, importance, tags, sections) => ({
  title, importance, tags, sections, project: null, status: 'draft', run: null
})
const why = { title: 'Problem', content: 'Preserve the order of writes.' }
const how = { title: 'Solution', content: 'Replay from a checkpoint.' }
const local = draft('Reprise à froid', 'high', ['this', 'obrain'], [why, how])
const sibling = draft('Separate project', 'medium', ['isolated'], [why])
const discussion = draft('Open discussion', 'low', [], [])
const proposals = [local, sibling, discussion]
const at = rfc => endpoint + '/' + rfc.id
const label = value => value[0].toUpperCase() + value.slice(1).replaceAll('_', ' ')
const urlPath = r => new URL(r.url()).pathname
const exact = name => ({ name, exact: true })
const field = (root, name) => root.getByLabel(name, { exact: true })
const button = (root, name) => root.getByRole('button', exact(name))
const dialog = (page, name) => page.getByRole('dialog', exact(name))
const row = (root, title) => root.locator('li.po-row').filter({ has: root.page().getByText(title, { exact: true }) })

async function session(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const auth = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(auth.ok())
  const headers = { Authorization: 'Bearer ' + (await auth.json()).token }
  const api = async (path, data) => {
    const response = await context.request.fetch(path, { method: data ? 'POST' : 'GET', data, headers, maxRedirects: 0 })
    assert(response.ok(), path + ' gave ' + response.status())
    const body = await response.text()
    return body ? JSON.parse(body) : undefined
  }
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', r => {
    if (r.resourceType() === 'script' && !urlPath(r).startsWith('/next/')) errors.push(urlPath(r))
    if (urlPath(r).startsWith(endpoint) && r.method() !== 'GET') requests.push(r.method() + ' ' + urlPath(r))
  })
  return { context, page, api }
}

async function setup(api) {
  await api('/api/workspaces', { name: 'Proposals', slug: workspace })
  for (const [rfc, slug] of [[local, 'rfc-alpha'], [sibling, 'rfc-beta']]) {
    rfc.project = (await api('/api/projects', { name: slug, slug, profile: 'work' })).id
    assert(rfc.project)
    await api('/api/workspaces/' + workspace + '/projects', { project_id: rfc.project })
  }
  assert.notEqual(local.project, sibling.project)
}

function check(rfc, answer) {
  for (const k of ['id', 'title', 'sections', 'tags', 'importance', 'status', 'created_by']) {
    assert.deepEqual(answer[k], rfc[k], k)
  }
  assert.equal(answer.protocol_run_id, rfc.run)
  assert.equal(answer.current_state, rfc.run ? rfc.status : null)
  if (rfc.project) {
    const next = { draft: 'propose', proposed: 'submit_review', under_review: 'accept', accepted: 'start_planning' }
    assert(answer.available_transitions.some(way => way.trigger === next[rfc.status]))
  } else assert.equal(answer.available_transitions, undefined)
}

async function send(page, method, path, body, trigger) {
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method() === method && urlPath(r) === path), trigger.click()
  ])
  const number = path === endpoint ? 72 : method === 'PATCH' ? 73 : undefined
  assert.equal(response.status(), number === 72 ? 201 : 200, method + ' ' + path)
  assert.deepEqual(response.request().postDataJSON(), body)
  writes.push({ number, method, path, action: body.action, status: response.status() })
  return response.json()
}

async function displayed(page, rfc) {
  const article = page.locator('article.po-page')
  const header = article.locator('header.po-thing')
  await header.getByRole('heading', exact(rfc.title)).waitFor()
  await header.getByText(label(rfc.status), { exact: true }).waitFor()
  await header.getByText(label(rfc.importance), { exact: true }).waitFor()
  assert.deepEqual(await header.locator('.po-tag').allTextContents(), rfc.tags.map(tag => '#' + tag))
  assert.equal(await article.locator('[id^="part-"]').count(), rfc.sections.length)
  for (const [i, section] of rfc.sections.entries()) {
    const part = article.locator('#part-' + i)
    await part.getByText(section.title, { exact: true }).waitFor()
    await part.getByText(section.content, { exact: true }).waitFor()
  }
  await article.getByText(rfc.id, { exact: true }).waitFor()
  assert.equal(urlPath(page), '/next' + route + '/' + rfc.id)
  if (!rfc.project) {
    await article.getByText('No step is available from this state.', { exact: true }).waitFor()
    assert.equal(await article.locator('.po-step-to').count(), 0)
  }
}

async function addSections(form, sections) {
  for (const { title, content } of sections) {
    await button(form, 'Add section').click()
    await field(form, 'Section title').last().fill(title)
    await field(form, 'Content').last().fill(content)
  }
}

async function create(page, rfc) {
  await page.goto(route)
  await button(page, 'New proposal').click()
  const form = dialog(page, 'New proposal')
  await field(form, 'Project').selectOption(rfc.project || '')
  const { title, sections, importance, tags } = rfc
  const body = { title, sections, importance, tags }
  if (rfc.project) body.project_id = rfc.project
  else await form.getByText(/Without a project/).waitFor()
  const save = button(form, 'Create')
  const before = requests.length
  if (rfc === local) {
    await save.click()
    await form.getByText('Title is required', { exact: true }).waitFor()
  }
  await field(form, 'Title').fill('  ' + title + '  ')
  await field(form, 'Importance').selectOption(importance)
  if (rfc === local) {
    await field(form, 'Tags').fill('this, rfc-status:accepted')
    await save.click()
    await form.getByText(/Tags starting with rfc-status/).waitFor()
    assert.equal(requests.length, before)
  }
  await field(form, 'Tags').fill(tags.join(' , , '))
  await addSections(form, sections)
  const answer = await send(page, 'POST', endpoint, body, save)
  assert(answer.id && answer.created_by)
  Object.assign(rfc, { id: answer.id, created_by: answer.created_by })
  check(rfc, answer)
  await displayed(page, rfc)
}

async function transition(page, trigger, word, status) {
  const go = page.locator('header.po-thing button').filter({ hasText: word })
  const answer = await send(page, 'POST', at(local) + '/transition', { action: trigger }, go)
  if (!local.run) {
    assert(answer.protocol_run_id)
    local.run = answer.protocol_run_id
  }
  local.status = status
  check(local, answer)
  await displayed(page, local)
}

async function edit(page, rfc, patch) {
  await page.locator('header.po-thing button.po-row-menu').click()
  await page.getByRole('menuitem', exact('Edit')).click()
  const form = dialog(page, 'Edit proposal')
  await form.waitFor()
  assert.equal(await field(form, 'Project').count(), 0)
  assert.equal(await field(form, 'Title').inputValue(), rfc.title)
  assert.equal(await field(form, 'Tags').inputValue(), rfc.tags.join(', '))
  assert.equal(await field(form, 'Importance').inputValue(), rfc.importance)
  assert.equal(await field(form, 'Section title').count(), rfc.sections.length)
  for (const [i, section] of rfc.sections.entries()) {
    assert.equal(await field(form, 'Section title').nth(i).inputValue(), section.title)
    assert.equal(await field(form, 'Content').nth(i).inputValue(), section.content)
  }
  if (patch.title) await field(form, 'Title').fill(patch.title)
  if (patch.importance) await field(form, 'Importance').selectOption(patch.importance)
  if (patch.tags) await field(form, 'Tags').fill(patch.tags.join(', '))
  if (patch.sections) {
    for (const _ of rfc.sections) await button(form, 'Remove section').first().click()
    await addSections(form, patch.sections)
  }
  const save = button(form, 'Save')
  if (Object.keys(patch).length) {
    const answer = await send(page, 'PATCH', at(rfc), patch, save)
    Object.assign(rfc, patch)
    check(rfc, answer)
  } else await save.click()
  await form.waitFor({ state: 'hidden' })
  await displayed(page, rfc)
}

async function verify({ page, api }, phase) {
  // Unlike GET /rfcs, reading the generic note does not reconcile its status.
  for (const rfc of proposals) {
    const note = await api('/api/notes/' + rfc.id)
    assert.equal(note.id, rfc.id)
    assert.equal(note.note_type, 'rfc')
    assert.equal(note.project_id, rfc.project)
    assert.equal(note.importance, rfc.importance)
    assert.equal(note.created_by, rfc.created_by)
    assert.deepEqual(JSON.parse(note.content), { title: rfc.title, sections: rfc.sections })
    const tags = [...rfc.tags, 'rfc-status:' + rfc.status]
    if (rfc.run) tags.push('rfc-run:' + rfc.run)
    assert.deepEqual(note.tags.sort(), tags.sort())
  }
  for (const rfc of proposals) check(rfc, await api(at(rfc)))
  const list = async (filters, expected) => {
    const query = new URLSearchParams({ ...filters, transitions: true })
    const result = await api(endpoint + '?' + query)
    assert.equal(result.total, expected.length)
    assert.deepEqual(result.items.map(r => r.id).sort(), expected.map(r => r.id).sort())
    for (const rfc of expected) check(rfc, result.items.find(it => it.id === rfc.id))
  }
  const scope = { workspace_slug: workspace }
  await list({}, proposals)
  await list(scope, [local, sibling])
  await list({ ...scope, status: 'draft' }, [sibling])
  await list({ project_id: local.project }, [local])
  await list({ project_id: sibling.project }, [sibling])
  await list({ workspace_slug: env.PO_TEST_WORKSPACE }, [])
  await page.goto(route)
  const main = page.locator('.po-page')
  const visible = async (...expected) => {
    for (const item of expected) {
      await row(main, item.title).getByText(label(item.status), { exact: true }).waitFor()
    }
    assert.equal(await main.locator('li.po-row').count(), expected.length)
  }
  await visible(local, sibling)
  await button(main, 'Filters').click()
  await field(main, 'All statuses').selectOption('draft')
  await row(main, local.title).waitFor({ state: 'detached' })
  await visible(sibling)
  await field(main, 'All projects').selectOption(local.project)
  await main.getByText('No matching proposals', { exact: true }).waitFor()
  await visible()
  await field(main, 'All statuses').selectOption(local.status)
  await visible(local)
  reads.push({ phase, project: local.project, id: local.id, run: local.run, status: local.status,
    global: discussion.id, sibling: sibling.id, sections: local.sections.length })
}

async function open(page, rfc) {
  await page.goto(route + '/' + rfc.id)
  await displayed(page, rfc)
}

async function qualify(browser) {
  for (const phase of ['create', 'edit', 'reopen']) {
    if (phase !== 'create') await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    const site = await session(browser)
    const { page } = site
    if (phase === 'create') {
      await setup(site.api)
      for (const rfc of [discussion, sibling, local]) await create(page, rfc)
      assert.equal(new Set(proposals.map(rfc => rfc.id)).size, 3)
      await transition(page, 'propose', 'Propose', 'proposed')
    } else {
      await verify(site, phase + ' after restart')
      await open(page, discussion)
      await open(page, sibling)
      if (phase === 'edit') await edit(page, sibling, { sections: [], tags: [], importance: 'low' })
      await open(page, local)
      if (phase === 'edit') {
        await edit(page, local, {})
        await edit(page, local, { title: 'Reprise après arrêt' })
        await transition(page, 'submit_review', 'Submit review', 'under_review')
        await edit(page, local, { sections: [how, why], tags: ['reviewed', 'this'], importance: 'critical' })
        await transition(page, 'accept', 'Accept', 'accepted')
      }
    }
    if (phase !== 'reopen') await verify(site, phase)
    await site.context.close()
    assert.deepEqual(errors, [])
  }
  assert.deepEqual(requests, writes.map(w => w.method + ' ' + w.path))
  assert.deepEqual(writes.map(w => w.number || w.action), [72, 72, 72, 'propose', 73, 73, 'submit_review', 73, 'accept'])
  console.log(JSON.stringify({ client: 'leptos', writes, reads, restarts: 2 }))
}

assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
assert(basename(env.TMPDIR).startsWith('po-ws-'))
require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
