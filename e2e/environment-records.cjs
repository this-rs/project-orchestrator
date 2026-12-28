// Four history writes on the launcher's disposable instance. No external
// environment, runner, webhook, image or deployment command is configured.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { dirname } = require('node:path')
const { execFile } = require('node:child_process')
const restart = require('node:util').promisify(execFile)
const env = process.env
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
const baseURL = env.PO_TEST_URL
assert.equal(new URL(baseURL).hostname, '127.0.0.1')
assert.equal(dirname(env.PO_TEST_RESTART), env.TMPDIR)
const project = env.PO_TEST_PROJECT
const projectPath = '/api/projects/' + project
const evidence = [], errors = [], sent = []
const button = (root, name) => root.getByRole('button', { name, exact: true })
const version = 'fixture-v1'

async function open(browser) {
  const context = await browser.newContext({baseURL, locale:'en-US'})
  const page = await context.newPage()
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', req => {
    const path = new URL(req.url()).pathname
    if (/^\/api\/(projects|environments|deployments)\//.test(path) && req.method() !== 'GET')
      sent.push([req.method(), path])
  })
  await page.goto('/next/')
  await page.locator('input[type=email]').fill(env.PO_TEST_EMAIL)
  await page.locator('input[type=password]').fill(env.PO_TEST_PASSWORD)
  const [login] = await Promise.all([page.waitForResponse(r => r.url().endsWith('/auth/login')),
    page.locator('button[type=submit]').click()])
  assert(login.ok())
  const headers = {Authorization: 'Bearer ' + (await login.json()).token}
  await page.locator('a[href="/next/workspace/convergence/overview"]').waitFor()
  await page.goto('/workspace/convergence/deployments')
  await button(page, 'New environment').waitFor()
  const get = async path => {
    const response = await context.request.get(path, {headers})
    assert.equal(response.status(), 200, path)
    return response.json()
  }
  async function submit(method, path, body) {
    const form = page.locator('dialog[open]')
    const [response] = await Promise.all([page.waitForResponse(r =>
      r.request().method() === method && new URL(r.url()).pathname === path),
      form.locator('button[type=submit]').click()])
    assert(response.ok(), method+' '+path+' '+response.status())
    const request = response.request().postDataJSON()
    assert.deepEqual(request, body)
    const result = await response.json()
    assert(result.id)
    await form.waitFor({state:'hidden'})
    evidence.push({method,path,request,id:result.id,status:response.status()})
    return result.id
  }
  return {page, get, submit, close: () => context.close()}
}

async function verify(client, id, record, edited) {
  const {page, get} = client
  const expected = edited ? 'Replay' : 'Rehearsal'
  const state = edited ? 'succeeded' : 'running'
  const matrix = await get(projectPath + '/deployment-matrix')
  assert.equal(matrix.length, 1)
  const [{environment:e,latest_deployment:d}] = matrix
  assert.deepEqual([e.id,e.project_id,e.kind,e.name,e.description],
    [id,project,'staging',expected,'Only a fixture'])
  assert.deepEqual(await get('/api/environments/' + id),e)
  assert.deepEqual([d.id,d.environment_id,d.version,d.status,d.notes],
    [record,id,version,state,edited ? 'Completed locally' : 'From legacy inventory'])
  assert.equal(!!d.finished_at, edited)
  const row = page.locator('.po-row').filter({hasText:expected+' · staging'})
  await row.getByText(state+' '+version,{exact:true}).waitFor()
  assert.equal(await row.count(), 1)
}

async function run(browser) {
  const c = await open(browser)
  await button(c.page,'New environment').click()
  const form = c.page.locator('dialog[open]')
  await form.locator('input').fill('Rehearsal')
  await form.locator('select').selectOption('staging')
  await form.locator('textarea').fill('Only a fixture')
  const id = await c.submit('POST', projectPath+'/environments',
    {name:'Rehearsal',kind:'staging',description:'Only a fixture'})
  await button(c.page,'Record a deployment').click()
  await form.locator('input').fill(version)
  await form.locator('select').selectOption('running')
  await form.locator('textarea').fill('From legacy inventory')
  const record = await c.submit('POST','/api/environments/'+id+'/deployments',
    {version,status:'running',notes:'From legacy inventory'})
  await verify(c,id,record,false)
  await c.close()
  await restart(env.PO_TEST_RESTART,[],{timeout:190000})
  const second = await open(browser)
  await verify(second,id,record,false)
  const edit = second.page.locator('dialog[open]')
  await button(second.page,'Edit environment').click()
  assert.equal(await edit.locator('input').inputValue(),'Rehearsal')
  await edit.locator('input').fill('Replay')
  assert.equal(await second.submit('PATCH','/api/environments/'+id,{name:'Replay'}),id)
  await second.page.locator('.po-row').filter({hasText:'Replay · staging'}).waitFor()
  await button(second.page,'Edit deployment record').click()
  assert.equal(await edit.locator('textarea').inputValue(),'From legacy inventory')
  await edit.locator('select').selectOption('succeeded')
  await edit.locator('textarea').fill('Completed locally')
  assert.equal(await second.submit('PATCH','/api/deployments/'+record,
    {status:'succeeded',notes:'Completed locally'}),record)
  await verify(second,id,record,true)
  await second.close()
  await restart(env.PO_TEST_RESTART,[],{timeout:190000})
  const third = await open(browser)
  await verify(third,id,record,true)
  await third.close()
  assert.deepEqual(errors,[])
  assert.deepEqual(sent,evidence.map(({method,path})=>[method,path]))
  assert.equal(sent.length,4)
  console.log(JSON.stringify({test:'Environment metadata and deployment history',writes:evidence,restarts:2}))
}

async function main() {
  const browser = await chromium.launch({headless:true,executablePath:env.PO_CHROMIUM || undefined})
  try { await run(browser) } finally { await browser.close() }
}
main().catch(e=>{ console.error(e);process.exitCode=1 })
