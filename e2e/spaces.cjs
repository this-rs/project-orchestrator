'use strict'
// Opt-in extension of forms.cjs. Use its authenticated browser and a second,
// read-only API context. The fixture file holds only server-generated IDs.
const assert = require('node:assert/strict')
const { readFileSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')

const clients = ['leptos', 'react']
const kinds = ['resources', 'components']
const base = '/api/workspaces'
const slug = owner => 'witness-' + owner
const overview = owner => '/workspace/' + slug(owner) + '/overview'
const home = (client, owner) => client === 'react' ? overview(owner) : '/next/'
const manage = (client, owner) => client === 'react' ? overview(owner) : '/next/workspace/' + slug(owner) + '/manage'
const exact = name => ({ name, exact: true })
const button = (root, name) => root.getByRole('button', exact(name))
const field = (root, name) => root.getByLabel(name, { exact: true })
const dialog = (page, name) => page.getByRole('dialog', exact(name))
const save = root => root.locator('button[type="submit"]')
const changes = owner => ({ name: 'Revised ' + owner, description: 'Details ' + owner })
const workspace = (owner, edited) => ({
  slug: slug(owner), metadata: null, name: 'Witness ' + owner, description: '',
  ...(edited ? changes(owner) : {}),
})
const asset = (owner, kind) => kind === 'resources'
  ? { name: 'Schema ' + owner, resource_type: 'other', file_path: 'spec/' + owner + '.json',
    url: 'https://example.invalid/' + owner + '.json', format: 'json', version: '1.2',
    description: 'Contract ' + owner }
  : { name: 'Worker ' + owner, component_type: 'service', runtime: 'rust',
    tags: ['this', 'obrain', owner], description: 'Job ' + owner }
const stored = (owner, kind, workspace_id) => ({
  ...asset(owner, kind), workspace_id,
  ...(kind === 'resources' ? { resource_type: 'Other', project_id: null, metadata: null }
    : { component_type: 'Service', config: null }),
})

function project(actual, expected) {
  const values = Object.fromEntries(Object.keys(expected).map(key => [key, actual[key]]))
  assert.deepEqual(values, expected)
  return values
}

async function visible(root, text) {
  const item = root.getByText(text, { exact: true }).first()
  await item.waitFor()
  const seen = (await item.innerText()).trim()
  assert.equal(seen, text)
  return seen
}

async function prefill(root, name, expected) {
  const input = field(root, name)
  await input.waitFor()
  await input.page().waitForFunction(([node, value]) => node.isConnected && node.value === value,
    [await input.elementHandle(), expected])
  const actual = await input.inputValue()
  assert.equal(actual, expected)
  return actual
}

async function editDialog(page, name) {
  await button(page, 'Actions for ' + name).click()
  await page.getByRole('menuitem', exact('Edit')).click()
  return dialog(page, 'Edit workspace')
}

module.exports = async function spaces({ phase, context, api, directory, url }) {
  assert.equal(process.env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(process.env.PO_TEST_WORKSPACE, 'forms-proof')
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert(['write', 'read-and-clear', 'read-deleted'].includes(phase))
  const ledger = join(directory, 'spaces-identities.json')
  const ids = phase === 'write' ? {} : JSON.parse(readFileSync(ledger, 'utf8'))
  const report = { ids, writes: [], invalid: [], reads: [], dom: [], guards: [] }

  async function get(path) {
    const response = await api.fetch(path, { method: 'GET', maxRedirects: 0 })
    assert.equal(response.status(), 200, path)
    return response.json()
  }

  async function screen(client, route, exercise, destination = route) {
    const page = await context.newPage()
    const sent = [], accepted = [], errors = []
    page.on('pageerror', err => errors.push(err.message))
    page.on('request', req => {
      const path = new URL(req.url()).pathname
      if (/^\/api\/(workspaces|resources|components)(\/|$)/.test(path)
          && !['GET', 'HEAD', 'OPTIONS'].includes(req.method())) sent.push(req)
    })
    async function invalid(number, trigger, root, message) {
      if (message) {
        await trigger.click()
        await visible(root, message)
      } else {
        await trigger.waitFor()
        assert(await trigger.isDisabled())
      }
      assert.equal(sent.length, 0, 'invalid form performed a write')
      report.invalid.push({ client, number, reason: message || 'disabled' })
    }
    async function submit(number, trigger, path, body, expected) {
      const method = number === 91 ? 'PATCH' : 'POST'
      const [response] = await Promise.all([
        page.waitForResponse(r => r.url() === url + path && r.request().method() === method),
        trigger.click(),
      ])
      const request = response.request()
      accepted.push(request)
      const actual = request.postDataJSON()
      assert.deepEqual(actual, body)
      const status = response.status()
      assert.equal(status, number === 91 ? 200 : 201, method + ' ' + path)
      const saved = await response.json()
      assert.match(saved.id, /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/)
      const ack = project(saved, { id: saved.id, ...expected })
      report.writes.push({ client, number, method, path, body: actual, status, ack })
      return saved.id
    }
    try {
      console.error(phase, client, route)
      await page.goto(url + route, { waitUntil: 'domcontentloaded' })
      const result = await exercise(page, submit, invalid)
      const current = new URL(page.url())
      assert.equal(current.origin, url)
      assert.equal(current.pathname.replace(/\/$/, ''), destination.replace(/\/$/, ''))
      assert.equal(sent.length, accepted.length, 'missing, repeated or unexpected workspace write')
      assert(sent.every((req, i) => req === accepted[i]))
      assert.deepEqual(errors, [], 'uncaught browser error')
      return result
    } finally {
      await page.close()
    }
  }

  async function create(client) {
    const react = client === 'react'
    const expected = { ...workspace(client, false), description: null }
    return screen(client, react ? '/workspace-selector' : '/next/', async (page, submit, invalid) => {
      await button(page, react ? 'Create a workspace' : 'New workspace').click()
      const root = react ? page : dialog(page, 'New workspace')
      const name = field(root, react ? 'Workspace name' : 'Name')
      await name.waitFor()
      const trigger = react ? button(page, 'Create') : save(root)
      await invalid(90, trigger, root, react ? null : 'Name is required')
      await name.fill(expected.name)
      const id = await submit(90, trigger, base, { name: expected.name }, expected)
      if (react) await page.waitForURL(url + overview(client))
      else await root.waitFor({ state: 'hidden' })
      await button(page, 'Actions for ' + expected.name).waitFor()
      return id
    }, home(client, client))
  }

  async function edit(owner, client) {
    const previous = workspace(owner, false)
    const expected = { id: ids[owner].id, ...workspace(owner, true) }
    await screen(client, home(client, owner), async (page, submit, invalid) => {
      const root = await editDialog(page, previous.name)
      await prefill(root, 'Name', previous.name)
      await prefill(root, 'Description', previous.description)
      await prefill(root, 'Slug', previous.slug)
      await field(root, 'Slug').fill('x')
      await invalid(91, save(root), root,
        'Use 2–64 lowercase letters (a–z), digits or hyphens. No leading or trailing hyphen.')
      await field(root, 'Slug').fill(previous.slug)
      await field(root, 'Name').fill(expected.name)
      await field(root, 'Description').fill(expected.description)
      await submit(91, save(root), base + '/' + previous.slug, changes(owner), expected)
      await root.waitFor({ state: 'hidden' })
      await button(page, 'Actions for ' + expected.name).waitFor()
    })
  }

  async function add(client, kind) {
    const resource = kind === 'resources'
    const title = resource ? 'Add resource' : 'Add component'
    const data = asset(client, kind)
    return screen(client, manage(client, client), async (page, submit, invalid) => {
      if (client === 'react') {
        const section = page.getByRole('region', { name: resource ? /^Resources\b/ : /^Components\b/ })
        await button(section, 'Add').first().click()
      } else await button(page, title).click()
      const root = dialog(page, title)
      await field(root, 'Name').fill(data.name)
      if (resource) {
        await invalid(94, save(root), root, 'File path is required')
        await field(root, 'File Path').fill(data.file_path)
        await field(root, 'URL').fill(data.url)
        await field(root, 'Format').fill(data.format)
        await field(root, 'Version').fill(data.version)
      } else {
        await field(root, 'Runtime').fill(data.runtime)
        await field(root, 'Tags').fill('this, , obrain, ' + client)
      }
      await field(root, 'Description').fill(data.description)
      const id = await submit(resource ? 94 : 95, save(root), base + '/' + slug(client) + '/' + kind,
        data, stored(client, kind, ids[client].id))
      await root.waitFor({ state: 'hidden' })
      await visible(page, data.name)
      return id
    })
  }

  async function guard(stage) {
    const path = base + '/forms-proof'
    const primary = await get(path)
    if (stage === 'initial') ids.primary = primary.id
    const projects = (await get(path + '/projects')).map(p => p.id).sort()
    assert.deepEqual(projects, JSON.parse(process.env.PO_TEST_PROJECTS).map(p => p.id).sort())
    const guard = { stage, projects, ...project(primary, {
      id: ids.primary, name: 'Forms Proof', slug: 'forms-proof',
    }) }
    guard.resources = await get(path + '/resources')
    assert.deepEqual(guard.resources, [])
    // The primary workspace is seeded after startup. On every subsequent
    // startup the architecture pass derives one service for each project.
    const components = await get(path + '/components')
    const names = phase === 'write' ? []
      : JSON.parse(process.env.PO_TEST_PROJECTS).map(p => p.name).sort()
    assert.equal(components.length, names.length, 'unexpected primary component count')
    assert.equal(new Set(components.map(c => c.id)).size, names.length)
    guard.components = components.map(component => {
      const { id, created_at, ...data } = component
      assert.match(id, /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/)
      assert(Number.isFinite(Date.parse(created_at)))
      return data
    }).sort((a, b) => a.name < b.name ? -1 : a.name === b.name ? 0 : 1)
    assert.deepEqual(guard.components, names.map(name => ({
      name, workspace_id: ids.primary, component_type: 'Service', runtime: '', description: '',
      tags: [], config: { derived_from: { file: 'Cargo.toml', line: 0, method: 'project', package: name } },
    })))
    const list = (await get(base + '?limit=100')).items
    guard.workspaces = list.map(w => w.id).sort()
    assert.deepEqual(guard.workspaces, stage === 'initial' ? [ids.primary]
      : [ids.primary, ...clients.map(c => ids[c].id)].sort())
    report.guards.push(guard)
    return list
  }

  async function verify(edited) {
    const stage = edited ? 'edited' : 'created'
    const list = await guard(stage)
    for (const owner of clients) {
      const expected = { id: ids[owner].id, ...workspace(owner, edited) }
      const path = base + '/' + expected.slug
      const actual = await get(path)
      assert.deepEqual(list.filter(w => w.id === expected.id), [actual])
      if (actual.description === null) actual.description = ''
      const read = { stage, workspace: project(actual, expected) }
      read.projects = await get(path + '/projects')
      assert.deepEqual(read.projects, [])
      for (const kind of kinds) {
        const id = ids[owner][kind]
        const row = await get('/api/' + kind + '/' + id)
        const listed = await get(path + '/' + kind)
        assert.deepEqual(listed, [row])
        read[kind] = { detail: project(row, { id, ...stored(owner, kind, expected.id) }),
          listed: listed.map(item => item.id) }
      }
      report.reads.push(read)
      for (const client of clients) {
        const values = { stage, client }
        const readForm = async page => {
          const root = await editDialog(page, expected.name)
          values.name = await prefill(root, 'Name', expected.name)
          values.slug = await prefill(root, 'Slug', expected.slug)
          values.description = await prefill(root, 'Description', expected.description)
        }
        await screen(client, manage(client, owner), async page => {
          const resource = asset(owner, 'resources')
          const component = asset(owner, 'components')
          values.resource = await visible(page, resource.name)
          values.file_path = await visible(page, resource.file_path)
          values.component = await visible(page, component.name)
          values.runtime = await visible(page, component.runtime)
          if (client === 'react') await readForm(page)
        })
        if (client === 'leptos') await screen(client, home(client, owner), readForm)
        report.dom.push(values)
      }
    }
  }

  if (phase === 'write') {
    await guard('initial')
    // With only forms-proof, React's selector auto-navigates to that workspace.
    // Leptos creates the second one before React opens the selector.
    for (const client of clients) {
      ids[client] = { id: await create(client) }
      for (const kind of kinds) ids[client][kind] = await add(client, kind)
    }
    await verify(false)
    writeFileSync(ledger, JSON.stringify(ids), { flag: 'wx' })
  } else if (phase === 'read-and-clear') {
    await verify(false)
    // Keep the slug fixed. Each editor changes the other client's workspace.
    for (const [i, owner] of clients.entries()) await edit(owner, clients[1 - i])
    await verify(true)
  } else await verify(true)
  return report
}
