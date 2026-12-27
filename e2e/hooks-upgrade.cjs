'use strict'
// python3 e2e/launch.py --leptos-only node e2e/hooks-upgrade.cjs
// Historical action #8 was retired. MCP install_hooks returns deprecated=true
// and no REST installer exists. Never probe the old POST or activate a hook.
const assert = require('node:assert/strict')
const { readFileSync, realpathSync, statSync } = require('node:fs')
const { lstat, mkdir, readFile, readdir, realpath, writeFile } = require('node:fs/promises')
const { basename, join } = require('node:path')
const restart = require('node:util').promisify(require('node:child_process').execFile)
const { env } = process
const baseURL = env.PO_TEST_URL
const project = env.PO_TEST_PROJECT
const forbidden = [], errors = [], checked = []
const install = /(?:install|set[ _-]?up|configure)[^\n]{0,40}hooks?\b|hooks?[ _-]?install/i

function isolated() {
  assert.equal(env.PO_ISOLATED_OBRAIN, '1')
  assert.equal(env.PO_LEPTOS_ONLY, '1')
  assert.notEqual(env.PO_TEST_SEMANTIC, '1')
  assert.notEqual(env.PO_TEST_CHAT, '1')
  assert.match(baseURL, /^http:\/\/127\.0\.0\.1:\d+$/)
  assert.equal(env.PO_TEST_WORKSPACE, 'convergence')
  assert.equal(realpathSync(env.TMPDIR), env.TMPDIR)
  assert.match(project, /^[0-9a-f-]{36}$/)
  assert(basename(env.TMPDIR).startsWith('po-ws-'))
  assert.equal(env.PO_TEST_RESTART, join(env.TMPDIR, 'restart'))
  assert(readFileSync(env.PO_TEST_RESTART).equals(readFileSync(join(__dirname, 'launch.py'))))
  for (const file of ['po-obrain-base', 'substrate.meta']) {
    assert(statSync(join(env.TMPDIR, 'base', file)).isFile())
  }
}

async function session(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const login = await context.request.post('/auth/login', {
    data: { email: env.PO_TEST_EMAIL, password: env.PO_TEST_PASSWORD }, maxRedirects: 0
  })
  assert(login.ok())
  const headers = { Authorization: 'Bearer ' + (await login.json()).token }
  const get = async path => {
    const response = await context.request.fetch(path, { headers, maxRedirects: 0, timeout: 60000 })
    assert(response.ok(), path + ' gave ' + response.status())
    return response.json()
  }
  const source = await get('/api/projects/ws-proof')
  assert.equal(source.id, project)
  assert.equal(source.root_path, join(env.TMPDIR, 'project'))
  assert.equal(source.name, 'Ws Proof')
  assert.equal(await realpath(source.root_path), source.root_path)
  // File watching and installing hooks are independent. Compare the
  // switch with the actual registration before inspecting the menu.
  const watcher = async () => {
    const {watched_projects} = await get('/api/watch')
    return watched_projects.some(item => item.project_id === project)
  }
  return {context, watcher}
}

// Create inert markers in a fresh directory, never in an initialized repository.
// mkdir without recursive mode refuses any existing directory or symlink.
async function markers() {
  const root = join(env.TMPDIR, 'project')
  for (const dir of ['.git', '.git/hooks', '.claude']) await mkdir(join(root, dir))
  const files = {
    '.git/hooks/pre-commit': 'inert fixture, no executable permissions\n',
    '.claude/settings.json': '{"hooks":{"PreToolUse":[]}}\n',
    '.claude/settings.local.json': '{"hooks":{"PostToolUse":[]}}\n'
  }
  for (const [file, text] of Object.entries(files)) {
    await writeFile(join(root, file), text, { flag: 'wx', mode: 0o600 })
  }
  return async () => {
    for (const dir of ['.git', '.git/hooks', '.claude']) {
      assert((await lstat(join(root, dir))).isDirectory(), dir)
    }
    assert.deepEqual(await readdir(join(root, '.git')), ['hooks'])
    assert.deepEqual(await readdir(join(root, '.git/hooks')), ['pre-commit'])
    assert.deepEqual((await readdir(join(root, '.claude'))).sort(), ['settings.json', 'settings.local.json'])
    for (const [file, text] of Object.entries(files)) {
      const path = join(root, file)
      const info = await lstat(path)
      assert(info.isFile() && (info.mode & 0o777) === 0o600, file)
      assert.equal(await readFile(path, 'utf8'), text, file)
    }
  }
}

async function absent(page, phase) {
  // Include hidden menu items, select options and controls with icon-only labels.
  const labels = await page.locator('button, a, [role=button], [role=menuitem], option, label')
    .evaluateAll(rows => rows.map(row => [row.textContent, row.title, row.getAttribute('aria-label'),
      row.getAttribute('href'), row.value].filter(Boolean).join(' ')))
  assert.deepEqual(labels.filter(label => install.test(label)), [], phase)
  assert.deepEqual(forbidden, [])
  checked.push(phase)
}

async function inspect({context, watcher}, phase) {
  const checkedBefore = await watcher()
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  await page.route(/^https?:/, route => {
    const request = route.request()
    const { origin, pathname } = new URL(request.url())
    const mutation = !['GET', 'HEAD'].includes(request.method())
    if (origin !== baseURL || /^\/api\/(?:admin\/install[-_]hooks|hooks(?:\/|$))/i.test(pathname) ||
        (mutation && pathname.startsWith('/api/'))) {
      forbidden.push(request.method() + ' ' + pathname)
      return route.abort()
    }
    if (request.resourceType() === 'script' && !pathname.startsWith('/next/')) errors.push(pathname)
    return route.continue()
  })
  const workspace = '/next/workspace/convergence/'
  await page.goto(workspace + 'admin')
  await page.getByRole('heading', { name: 'Administration', exact: true }).waitFor()
  const maintenance = page.locator('[data-upkeep="' + project + '"]')
  const analysis = page.locator('[data-code-analysis="ws-proof"]')
  await maintenance.waitFor()
  await analysis.waitFor()
  await absent(page, phase + ' admin')
  for (const [command, label] of [[maintenance, 'maintenance'], [analysis, 'code analysis']]) {
    await command.click()
    const form = page.locator('dialog[open]')
    await form.getByLabel('Operation', { exact: true }).waitFor()
    await absent(page, phase + ' ' + label)
    await form.getByRole('button', { name: 'Cancel', exact: true }).click()
    await form.waitFor({ state: 'hidden' })
  }
  await page.goto(workspace + 'projects/ws-proof')
  await page.getByRole('heading', { name: 'Ws Proof', exact: true }).waitFor()
  const controls = page.locator('.po-thing-does')
  await controls.getByRole('switch', { checked: checkedBefore }).waitFor()
  await controls.getByRole('button', { name: 'Sync', exact: true }).waitFor()
  await controls.getByRole('button', { name: 'Actions for Ws Proof', exact: true }).click()
  await page.getByRole('menuitem', { name: 'Edit', exact: true }).waitFor()
  await absent(page, phase + ' project menu')
  assert.equal(await watcher(), checkedBefore, 'inspection changed the project watcher')
  await context.close()
  assert.deepEqual(forbidden, [])
  assert.deepEqual(errors, [])
}

async function qualify(browser) {
  const before = await session(browser)
  const verify = await markers()
  await verify()
  await inspect(before, 'initial')
  await verify()
  await restart(env.PO_TEST_RESTART, [], { timeout: 190000 })
  const after = await session(browser)
  await verify()
  await inspect(after, 'reopened')
  await verify()
  console.log(JSON.stringify({ client: 'leptos', retired: 8, checked, forbidden, restarts: 1 }))
}

isolated()
require('playwright').chromium.launch({ headless: true, executablePath: env.PO_CHROMIUM }).then(async browser => {
  try { await qualify(browser) } finally { await browser.close() }
}).catch(error => { console.error(error); process.exitCode = 1 })
