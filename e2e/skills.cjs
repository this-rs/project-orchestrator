'use strict'
// Opt-in, disposable skills_runner.py only. Do not intercept requests or patch
// form state. Read the actual server with a separate authenticated context.
const assert = require('node:assert/strict')
const { createHash } = require('node:crypto')
const { readFileSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')
const { chromium, request } = require('playwright')

const env = process.env
const phase = process.argv[2]
const url = env.PO_TEST_URL
assert.equal(env.PO_TEST_SKILLS, '1')
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_TEST_WORKSPACE, 'forms-proof')
assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/)
assert(['write', 'read-and-clear', 'read-deleted'].includes(phase))
assert(['0', '1'].includes(env.PO_SKILL_IMPORT))
const with_import = env.PO_SKILL_IMPORT === '1'
const projects = JSON.parse(env.PO_TEST_PROJECTS)
assert.deepEqual(projects.map(p => p.slug), ['this', 'this-harness', 'obrain', 'llama-obrain'])
const clients = ['react', 'leptos']
const ledger = edited => join(env.PO_PROOF_DIR, edited ? 'skills-edited.json' : 'skills-new.json')
const ids = phase === 'write' ? [] : JSON.parse(readFileSync(ledger(phase === 'read-deleted'), 'utf8'))
const report = { phase, projects, ids, with_import, writes: [], invalid: [], fixtures: [], reads: [], dom: [] }
const base = '/api/skills'
const route = '/workspace/forms-proof/skills'
const at = id => base + '/' + id
const payload = i => ({ project_id: projects[i].id, name: 'Review ' + clients[i],
  description: 'Check changes for ' + clients[i], tags: ['review', clients[i]] })
const expected = (i, stage) => ({
  ...payload(i % 2), project_id: projects[i].id, trigger_patterns: [],
  status: i >= 2 ? 'imported' : stage === 'created' ? 'emerging' : 'active',
})
const note = i => ({
  project_id: projects[i].id, content: 'Check the tests for ' + clients[i % 2] + '.',
  note_type: 'tip', importance: 'medium', tags: i >= 2 ? ['member', 'imported'] : ['member'],
})
const exact = name => ({ name, exact: true })
const button = (root, name) => root.getByRole('button', exact(name))
const field = (root, name) => root.getByLabel(name, { exact: true })
const text = (root, value) => root.getByText(value, { exact: true })
const dialog = (page, name) => page.getByRole('dialog', exact(name))
const save = root => root.locator('button[type="submit"]')
const row = (page, i) => page.getByRole('listitem')
  .filter({ has: text(page, payload(i % 2).name) }).filter({ has: text(page, projects[i].name) })
const digest = value => createHash('sha256').update(JSON.stringify(value, (_, item) =>
  item && typeof item === 'object' && !Array.isArray(item)
    ? Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]])) : item)).digest('hex')

function fields(actual, expected) {
  const values = Object.fromEntries(Object.keys(expected).map(key => [key, actual[key]]))
  assert.deepEqual(values, expected)
  return values
}

async function visible(root, value) {
  const label = text(root, value)
  await label.waitFor()
  const actual = (await label.textContent()).trim()
  assert.equal(actual, value)
  return actual
}

async function choose(page, root, client, label, project) {
  if (client === 'leptos') await field(root, label).selectOption(project.id)
  else {
    await root.getByRole('combobox', exact(label)).click()
    await page.getByRole('option', exact(project.name)).click()
  }
}

let context, api
async function http(path, status = 200, method = 'GET', data) {
  const response = await api.fetch(path, { method, data, maxRedirects: 0 })
  assert.equal(response.status(), status, method + ' ' + path + ' returned ' + response.status())
  return response
}
const read = async path => (await http(path)).json()

async function screen(client, action) {
  const page = await context.newPage()
  const entry = client === 'leptos' ? '/next' + route + '/manage' : route
  const errors = [], sent = [], acknowledged = []
  page.on('pageerror', err => errors.push(err.message))
  page.on('request', req => {
    if (/^\/api\/(skills|notes)(\/|$)/.test(new URL(req.url()).pathname)
        && !['GET', 'HEAD', 'OPTIONS'].includes(req.method())) sent.push(req)
  })
  async function invalid(number, trigger, root, reason) {
    await trigger.click()
    await visible(root, reason)
    assert.equal(sent.length, 0)
    report.invalid.push({ number, client, reason })
  }
  async function submit(number, trigger, path, body, result) {
    const method = number === 81 ? 'PUT' : 'POST'
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url() === url + path && r.request().method() === method),
      trigger.click(),
    ])
    const req = response.request()
    acknowledged.push(req)
    const actual = req.postDataJSON()
    assert.deepEqual(actual, body)
    const status = response.status()
    assert.equal(status, number === 81 ? 200 : 201, method + ' ' + path)
    const reply = await response.json()
    const key = number === 82 ? 'skill_id' : 'id'
    const id = reply[key]
    assert.match(id, /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/)
    const ack = fields(reply, { [key]: id, ...result })
    // The full signed export is compared above. Keep only its digest in the artifact.
    if (number === 82) actual.package = digest(actual.package)
    report.writes.push({ client, number, method, path, body: actual, status, ack })
    return id
  }
  try {
    console.error(phase, client, entry)
    const start = client === 'leptos' ? '/next' + route : route
    await page.goto(url + start, { waitUntil: 'domcontentloaded' })
    if (client === 'leptos') {
      // Reach the editor through its link. A direct load would hide a
      // broken jump to a legacy /manage address in mixed packages.
      const manage = page.locator('a.vw-bouton[href="' + entry + '"]')
      await manage.click()
      await page.waitForURL(url + entry)
      assert.equal(sent.length, 0)
    }
    const suffix = await action(page, submit, invalid)
    const current = new URL(page.url())
    assert.equal(current.origin, url)
    assert.equal(current.pathname, entry + (suffix || ''))
    assert.equal(sent.length, acknowledged.length, 'repeated or unexpected write')
    assert(sent.every((req, i) => req === acknowledged[i]))
    assert.deepEqual(errors, [], 'uncaught browser error')
  } finally {
    await page.close()
  }
}

async function create(client, i) {
  await screen(client, async (page, submit, invalid) => {
    if (i === 0) await visible(page, 'No skills yet')
    else await row(page, 0).waitFor()
    await button(page, 'New skill').click()
    const root = dialog(page, 'Create skill')
    await invalid(80, save(root), root, 'Name is required')
    const values = payload(i)
    await choose(page, root, client, 'Project', projects[i])
    await field(root, 'Name').fill(' ' + values.name + ' ')
    await field(root, 'Description').fill(' ' + values.description + ' ')
    await field(root, 'Tags').fill(' review, , ' + client + ', ')
    const id = await submit(80, save(root), base, values, expected(i, 'created'))
    ids.push({ id })
    await root.waitFor({ state: 'hidden' })
    await visible(row(page, i), 'Emerging')
  })
}

async function update(client, i) {
  const id = ids[i].id
  // Invalid transitions are refused even with a second changed field. Preserve
  // the original name. This API probe never counts as a browser submission.
  const refused = await http(at(id), 400, 'PUT', { name: 'Discard', status: 'imported' })
  const before = fields(await read(at(id)), { id, ...expected(i, 'created') })
  report.invalid.push({ number: 81, probe: at(id), status: refused.status(), before })
  await screen(client, async (page, submit) => {
    const item = row(page, i)
    await visible(item, 'Emerging')
    let trigger
    if (client === 'react') {
      await button(item, 'Status: Emerging. Change status').click()
      trigger = page.getByRole('menuitemradio', exact('Active'))
    } else {
      await button(item, 'Actions for ' + before.name).click()
      await page.getByRole('menuitem', exact('Edit')).click()
      const root = dialog(page, 'Edit')
      assert.equal(await field(root, 'Name').inputValue(), before.name)
      assert.equal(await field(root, 'Description').inputValue(), before.description)
      assert.equal(await field(root, 'Tags').inputValue(), before.tags.join(', '))
      assert.equal(await field(root, 'Status').inputValue(), 'emerging')
      await field(root, 'Status').selectOption('active')
      trigger = save(root)
    }
    await submit(81, trigger, at(id), { status: 'active' }, { id, ...expected(i, 'active') })
    await visible(item, 'Active')
  })
}

async function transfer(client, i) {
  const source = at(ids[i].id)
  const created = await (await http('/api/notes', 201, 'POST', note(i))).json()
  const member = fields(created, { id: created.id, ...note(i) })
  ids[i].note = member.id
  await http(source + '/members', 201, 'POST', { entity_type: 'note', entity_id: member.id })
  const path = source + '/export?source_project_name=' + projects[i].slug
  const bundle = await read(path)
  assert([1, 2, 3].includes(bundle.schema_version))
  assert.equal(bundle.metadata.source_project, projects[i].slug)
  fields(bundle.skill, { name: payload(i).name, description: payload(i).description, tags: payload(i).tags })
  assert.equal(bundle.notes.length, 1)
  assert.equal(bundle.notes[0].content, member.content)
  assert.deepEqual(bundle.decisions, [])
  for (const key of ['source_did', 'signature_hex', 'content_hash', 'signed_at']) {
    assert.equal(typeof bundle.signature?.[key], 'string', 'native signed export required')
    assert(bundle.signature[key].trim())
  }
  report.fixtures.push({ path, member, signed: true, package: digest(bundle) })
  const destination = projects[i + 2]
  await screen(client, async (page, submit, invalid) => {
    await row(page, i).waitFor()
    await button(page, 'Import').click()
    const root = dialog(page, 'Import skill package')
    await choose(page, root, client, 'Destination project', destination)
    await invalid(82, save(root), root, 'Choose a skill package (.json) first')
    await root.locator('input[type="file"]').setInputFiles({
      name: 'skill.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(bundle)),
    })
    const preview = root.getByRole('region', exact('Package preview'))
    await preview.waitFor()
    assert((await preview.innerText()).includes(payload(i).name))
    if (client === 'leptos') {
      await button(root, 'Package preview').click()
      assert.deepEqual(JSON.parse(await root.locator('pre').textContent()), bundle)
      await root.getByRole('checkbox').check()
    }
    const body = { project_id: destination.id, package: bundle, conflict_strategy: 'skip' }
    const id = await submit(82, save(root), base + '/import', body, {
      notes_created: 1, decisions_imported: 0, was_merged: false, source_project: projects[i].slug,
    })
    await root.waitFor({ state: 'hidden' })
    const members = await read(at(id) + '/members')
    assert.equal(members.notes.length, 1)
    ids.push({ id, note: members.notes[0].id })
    if (client === 'react') {
      await page.waitForURL(url + route + '/' + id)
      // A context template can render its own Markdown H1 with the same title.
      const heading = page.locator('header').getByRole('heading', {
        level: 1, name: payload(i).name, exact: true,
      })
      await heading.waitFor()
      assert.equal((await heading.innerText()).trim(), payload(i).name)
      return '/' + id
    }
    await visible(row(page, i + 2), 'Imported')
  })
}

async function verify(stage) {
  const snapshot = { stage, lists: [], details: [], members: [] }
  for (const [i, project] of projects.entries()) {
    const list = await read(base + '?project_id=' + project.id + '&offset=0&limit=100')
    const listed = list.items.map(row => row.id)
    assert.deepEqual(listed, ids[i] ? [ids[i].id] : [])
    assert.equal(list.total, listed.length)
    snapshot.lists.push(listed)
    if (!ids[i]) continue
    const id = ids[i].id
    const actual = await read(at(id))
    assert.deepEqual(list.items, [actual])
    snapshot.details.push(fields(actual, { id, ...expected(i, stage) }))
    const members = await read(at(id) + '/members')
    assert.deepEqual(members.decisions, [])
    assert.equal(members.notes.length, stage === 'imported' ? 1 : 0)
    snapshot.members.push(members.notes.map(member =>
      fields(member, { id: ids[i].note, ...note(i) })))
  }
  report.reads.push(snapshot)
  if (stage === 'empty') return
  for (const client of clients) {
    await screen(client, async page => {
      const rows = []
      for (const [i, detail] of snapshot.details.entries()) {
        const item = row(page, i)
        const status = detail.status[0].toUpperCase() + detail.status.slice(1)
        const name = await visible(item, detail.name)
        const description = await visible(item, detail.description)
        const project = await visible(item, projects[i].name)
        const observed = await visible(item, status)
        if (client === 'react') assert.equal(await item.getByRole('link', exact(name)).getAttribute('href'),
          route + '/' + detail.id)
        rows.push({ name, description, project, status: observed })
      }
      report.dom.push({ stage, client, rows })
    })
  }
}

async function main() {
  const browser = await chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM })
  try {
    report.chromium = browser.version()
    context = await browser.newContext({ locale: 'en-US', viewport: { width: 1250, height: 800 } })
    const login = await context.request.post(url + '/auth/login', {
      data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0,
    })
    assert(login.ok())
    const { token } = await login.json()
    assert(token)
    api = await request.newContext({ baseURL: url, extraHTTPHeaders: { Authorization: 'Bearer ' + token } })
    if (phase === 'write') {
      await verify('empty')
      for (const [i, client] of clients.entries()) await create(client, i)
      await verify('created')
      writeFileSync(ledger(false), JSON.stringify(ids), { flag: 'wx' })
    } else if (phase === 'read-and-clear') {
      await verify('created')
      for (const i of [0, 1]) await update(clients[1 - i], i)
      await verify('active')
      if (with_import) {
        for (const i of [0, 1]) await transfer(clients[1 - i], i)
        await verify('imported')
      }
      writeFileSync(ledger(true), JSON.stringify(ids), { flag: 'wx' })
    } else await verify(with_import ? 'imported' : 'active')
    report.checked_skills = ids.length
    console.log(JSON.stringify(report))
  } finally {
    await api?.dispose()
    await browser.close()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
