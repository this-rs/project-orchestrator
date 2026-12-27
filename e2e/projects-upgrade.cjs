// Exercise writes 56–61 and 92–93 of the legacy UI inventory on a private
// Obrain base. Only the empty workspace is seeded outside the browser.
const assert = require('node:assert/strict')
const { promisify } = require('node:util')
const restart = promisify(require('node:child_process').execFile)
const { env } = process
const space = 'upgrade-check'
const workspace = '/api/workspaces/' + space
const route = '/workspace/' + space
const slug = 'proof-project'
const due = '2030-01-02'
const date = due + 'T00:00:00Z'

function expected(ids, edited) {
  const phase = edited ? 'après' : 'avant'
  const objective = { status: 'open', target_date: edited ? null : date }
  return {
    project: { id: ids.project, slug, profile: 'work', name: 'Projet ' + phase, description: 'Dossier ' + phase },
    own: { ...objective, id: ids.own, project_id: ids.project, title: 'Lot ' + phase, description: 'Prototype ' + phase },
    shared: { ...objective, id: ids.shared, workspace_id: ids.workspace, tags: ['upgrade'],
      title: 'Équipe ' + phase, description: 'Budget ' + phase },
    release: { id: ids.release, project_id: ids.project, version: '1.2.3', title: 'Essai', description: 'Version témoin',
      target_date: date, status: edited ? 'released' : 'planned' }
  }
}

function checkFields(actual, wanted, label) {
  for (const [field, value] of Object.entries(wanted)) {
    const where = label + '.' + field
    // UTC is serialized as either Z or +00:00, depending on the endpoint.
    if (field === 'target_date' && value !== null) assert.equal(Date.parse(actual[field]), Date.parse(value), where)
    else assert.deepEqual(actual[field], value, where)
  }
}

function checkWrites(writes, ids) {
  assert.deepEqual(writes, [
    'POST /api/projects',
    'POST ' + workspace + '/projects', // workspace membership belongs to project creation
    'POST /api/projects/' + ids.project + '/milestones',
    'POST /api/projects/' + ids.project + '/releases',
    'POST ' + workspace + '/milestones',
    'PATCH /api/projects/' + slug,
    'PATCH /api/releases/' + ids.release,
    'PATCH /api/milestones/' + ids.own,
    'PATCH /api/workspace-milestones/' + ids.shared
  ])
}

async function readBack(get, ids, edited) {
  const wanted = expected(ids, edited)
  const members = await get(workspace + '/projects')
  assert.deepEqual(members.map(p => p.id), [ids.project])
  checkFields(await get('/api/projects/' + slug), wanted.project, 'project')
  checkFields((await get('/api/milestones/' + ids.own)).milestone, wanted.own, 'project objective')
  checkFields(await get('/api/workspace-milestones/' + ids.shared), wanted.shared, 'workspace objective')
  const release = (await get('/api/releases/' + ids.release)).release
  checkFields(release, wanted.release, 'release')
  if (edited) assert(Number.isFinite(Date.parse(release.released_at)), 'missing release time')
  else assert.equal(release.released_at, null)

  // Look for duplicates, missing rows and leakage across project/space filters,
  // even when reads by id still work. Read both pages without assuming order.
  const objectives = workspace + '/objectives?limit=1'
  const pages = await Promise.all([get(objectives + '&offset=0'), get(objectives + '&offset=1')])
  for (const page of pages) {
    assert.equal(page.total, 2)
    assert.equal(page.items.length, 1)
  }
  assert.deepEqual(pages.map(page => page.items[0].id).sort(), [ids.own, ids.shared].sort())
  for (const [filter, row] of [['of=workspace', wanted.shared], ['project_id=' + ids.project, wanted.own]]) {
    const page = await get(objectives + '&' + filter)
    assert.equal(page.total, 1, filter)
    assert.deepEqual(page.items.map(item => [item.id, item.title]), [[row.id, row.title]], filter)
  }
  return release.released_at
}

const pathOf = r => new URL(r.url()).pathname
const button = (root, name) => root.getByRole('button', { name, exact: true })
const heading = (page, name) => page.getByRole('heading', { level: 1, name, exact: true }).waitFor()
const releaseRow = page => page.locator('li.po-row').filter({ hasText: '1.2.3 — Essai' })
const objectiveURL = (key, id) => route + (key === 'own' ? '/project-milestones/' : '/milestones/') + id

async function write(page, method, path, click) {
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method() === method && pathOf(r) === path), click()
  ])
  assert(response.ok(), method + ' ' + path + ' returned ' + response.status())
  return response
}

async function save(page, method, path, record) {
  const form = page.locator('dialog[open]')
  const fields = form.locator('input:not([type=date])')
  if (record.slug) {
    await fields.first().fill(record.name)
    if (method === 'POST') {
      await fields.nth(1).fill(record.slug)
      await form.locator('select').selectOption(record.profile)
    }
  } else {
    if (record.version) await fields.first().fill(record.version)
    await fields.nth(record.version ? 1 : 0).fill(record.title)
    if (record.tags && method === 'POST') await fields.nth(1).fill(record.tags.join(','))
    await form.locator('input[type=date]').fill(record.target_date ? due : '')
  }
  await form.locator('textarea').fill(record.description)
  const response = await write(page, method, path, () => form.locator('button[type=submit]').click())
  await form.waitFor({ state: 'hidden' })
  if (method === 'POST') {
    const created = await response.json()
    assert.match(created.id, /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/)
    checkFields(created, { ...record, id: created.id }, 'created ' + path)
    return created.id
  }
}

async function create(page, ids) {
  await page.goto(route + '/projects')
  await button(page.locator('.po-page-head'), 'New project').click()
  const project = expected(ids, false).project
  ids.project = await save(page, 'POST', '/api/projects', project)
  await heading(page, project.name)
  const before = expected(ids, false)
  const at = '/api/projects/' + ids.project
  await button(page, 'Add objective').click()
  ids.own = await save(page, 'POST', at + '/milestones', before.own)
  await button(page, 'Add release').click()
  ids.release = await save(page, 'POST', at + '/releases', before.release)
  await releaseRow(page).waitFor()
  await page.goto(route + '/milestones')
  await button(page.locator('.po-page-head'), 'Add objective').click()
  ids.shared = await save(page, 'POST', workspace + '/milestones', before.shared)
  assert.equal(new Set(Object.values(ids)).size, 5)
}

async function edit(page, path, record) {
  await page.locator('.po-thing-does .po-row-menu').click()
  await page.getByRole('menuitem', { name: 'Edit', exact: true }).click()
  await save(page, 'PATCH', path, record)
  await heading(page, record.name || record.title)
}

async function reopen(page, ids, editing) {
  const visible = expected(ids, !editing)
  const after = expected(ids, true)
  const projectURL = route + '/projects/' + slug
  await page.goto(projectURL)
  await heading(page, visible.project.name)
  assert.equal(pathOf(page), '/next' + projectURL)
  await page.locator('.po-said').getByText(visible.project.description, { exact: true }).waitFor()
  const status = releaseRow(page).locator('.po-status-choice')
  await status.filter({ hasText: editing ? 'Planned' : 'Released' }).waitFor()
  if (editing) {
    await edit(page, '/api/projects/' + slug, after.project)
    await status.click()
    await write(page, 'PATCH', '/api/releases/' + ids.release, () =>
      page.getByRole('menuitemradio', { name: 'Released', exact: true }).click())
    await status.filter({ hasText: 'Released' }).waitFor()
  }
  for (const key of ['own', 'shared']) {
    await page.goto(objectiveURL(key, ids[key]))
    await heading(page, visible[key].title)
    await page.locator('.po-said').getByText(visible[key].description, { exact: true }).waitFor()
    if (editing) {
      const prefix = key === 'own' ? '/api/milestones/' : '/api/workspace-milestones/'
      await edit(page, prefix + ids[key], after[key])
    }
  }
}

async function qualify(browser) {
  const baseURL = env.PO_TEST_URL
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  assert.equal(new URL(baseURL).hostname, '127.0.0.1')
  assert.equal(env.PO_TEST_RESTART, require('node:path').join(env.TMPDIR, 'restart'))
  const ids = {}, writes = [], errors = []
  let releasedAt
  for (const phase of ['create', 'edit', 'reread']) {
    if (phase !== 'create') await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
    const context = await browser.newContext({ baseURL, locale: 'en-US' })
    const page = await context.newPage()
    page.on('pageerror', e => errors.push(e.message))
    page.on('request', r => {
      const path = pathOf(r)
      if (r.resourceType() === 'script' && !path.startsWith('/next/')) errors.push(path)
      if (/^(POST|PATCH|PUT|DELETE)$/.test(r.method()) &&
          /^\/api\/(projects|workspaces|milestones|workspace-milestones|releases)(\/|$)/.test(path)) {
        writes.push(r.method() + ' ' + path)
      }
    })
    await page.goto('/workspace-selector')
    await page.locator('input[type=email]').fill(env.PO_TEST_EMAIL)
    await page.locator('input[type=password]').fill(env.PO_TEST_PASSWORD)
    const login = await write(page, 'POST', '/auth/login', () => page.locator('button[type=submit]').click())
    const headers = { Authorization: 'Bearer ' + (await login.json()).token }
    const get = async path => {
      const response = await context.request.get(path, { headers })
      assert.equal(response.status(), 200, path)
      return response.json()
    }
    await page.locator('a[href="/next/workspace/convergence/overview"]').waitFor()
    if (phase === 'create') {
      const seeded = await context.request.post('/api/workspaces', { headers, data: { name: 'Upgrade', slug: space } })
      assert.equal(seeded.status(), 201)
      ids.workspace = (await seeded.json()).id
      assert(ids.workspace)
      await create(page, ids)
      await readBack(get, ids, false)
    } else if (phase === 'edit') {
      await readBack(get, ids, false)
      await reopen(page, ids, true)
      releasedAt = await readBack(get, ids, true)
    } else {
      assert.equal(await readBack(get, ids, true), releasedAt)
      await reopen(page, ids, false)
    }
    await context.close()
    assert.deepEqual(errors, [])
    console.error('projects-upgrade', phase, 'OK')
  }
  checkWrites(writes, ids)
  console.log(JSON.stringify({ ids, writes, releasedAt, restarts: 2 }))
}

module.exports = { checkWrites, readBack, expected }
if (require.main === module) {
  require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
    try { await qualify(browser) } finally { await browser.close() }
  }).catch(error => { console.error(error); process.exitCode = 1 })
}
