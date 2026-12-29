// Only the disposable PO service created by launch.py. A deployment below
// is a historical record: this suite does not connect to any environment.
const assert = require('node:assert/strict')
const { chromium } = require('playwright')
const { join, dirname } = require('node:path')
const { writeFile } = require('node:fs/promises')
const { randomUUID } = require('node:crypto')
const env = process.env
const baseURL = env.PO_TEST_URL
assert.equal(env.PO_ISOLATED_OBRAIN, '1')
assert.equal(env.PO_LEPTOS_ONLY, '1')
assert.equal(new URL(baseURL).hostname, '127.0.0.1')
assert.equal(dirname(env.PO_TEST_RESTART), env.TMPDIR)
const root = '/next/workspace/convergence/'
const project_id = env.PO_TEST_PROJECT
const visible = { timeout: 30000 }

async function run(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const page = await context.newPage()
  const errors = [], checked = [], scripts = new Set()
  page.on('pageerror', e => errors.push(e.message))
  context.on('request', r => {
    const url = new URL(r.url())
    if (r.resourceType() === 'script' || url.pathname.startsWith('/assets/')) scripts.add(url.pathname)
  })
  await page.goto('/workspace/convergence')
  await page.locator('input[type=email]').fill(env.PO_TEST_EMAIL)
  await page.locator('input[type=password]').fill(env.PO_TEST_PASSWORD)
  const login = page.waitForResponse(r => r.url().endsWith('/auth/login'))
  await page.locator('button[type=submit]').click()
  const auth = await login
  assert(auth.ok())
  const headers = { Authorization: 'Bearer '+(await auth.json()).token }
  const api = async (method, path, data) => {
    const r = await context.request.fetch('/api/'+path, { method, headers, data, timeout: 60000 })
    assert(r.ok(), method+' '+path+' '+r.status())
    return r.json()
  }
  const post = (path, data) => api('POST', path, data)
  const get = path => api('GET', path)
  await page.locator('.po-page .po-row-link').filter({ hasText: 'Ws Proof' }).waitFor(visible)
  const plan = await post('plans', { title: 'Release train', description: 'fixture', project_id })
  const environment = await post('projects/'+project_id+'/environments', { name: 'Isolated test', kind:'dev' })
  await post('environments/'+environment.id+'/deployments', { version:'v21-rehearsal', status:'succeeded' })
  const protocol = await post('protocols', {project_id, name:'Test protocol', states:[
    { name:'start',state_type:'start' },{ name:'done',state_type:'terminal' }
  ], transitions:[{ from_state:'start', to_state:'done', trigger:'complete' }] })
  const trigger = await post('event-triggers', {name:'Trigger for '+project_id, protocol_id:protocol.id,
    enabled:false, project_scope:project_id, entity_type_pattern:randomUUID() })
  const elsewhere = await post('projects', { name:'Elsewhere', slug:'elsewhere', profile:'work' })
  await post('event-triggers', {name:'Foreign trigger', protocol_id:protocol.id, enabled:false,
    project_scope:elsewhere.id, entity_type_pattern:randomUUID() })
  await writeFile(join(env.TMPDIR, 'project', 'fixture.rs'), 'pub fn rehearsal_symbol() -> bool {true}\n', {flag:'wx'})
  const indexed = await post('projects/ws-proof/sync?force=true', {})
  assert(!indexed.skipped_reason)
  const ready = value => page.locator('.po-page').getByText(value, {exact:false}).first().waitFor(visible)
  const open = async (segment, path, scope={}) => {
    const response = page.waitForResponse(r => new URL(r.url()).pathname === '/api/'+path && r.request().method()==='GET')
    await page.goto('/workspace/convergence/'+segment)
    const r = await response
    assert(r.ok(), path+' '+r.status())
    for(const [key,value] of Object.entries(scope)) assert.equal(new URL(r.url()).searchParams.get(key),value)
    assert.equal(new URL(page.url()).pathname, root+segment.split('?')[0])
    await page.locator('.po-page h1').waitFor(visible)
    checked.push(segment)
    return r.json()
  }
  const workspace = {workspace_slug:'convergence'}
  await open('trajectory','plans',workspace)
  await page.locator('.po-page a[href="'+root+'plans/'+plan.id+'"]').filter({hasText:plan.title}).waitFor(visible)
  await open('plans/'+plan.id+'/runner','plans/'+plan.id+'/runs')
  await ready(plan.title)
  await ready('Nothing to carry out')
  await ready('No pipeline runs yet')
  // An account's day can span projects outside this workspace.
  const day = '2026-12-27'
  const createTask = (id, title) => post('plans/'+id+'/tasks', {title, description:'Test task'})
  const task = await createTask(plan.id,'Keep this link')
  const otherPlan = await post('plans', {title:'Outside',description:'fixture', project_id:elsewhere.id})
  const other = await createTask(otherPlan.id,'Hidden task')
  const link = id => 'day-plan/tasks/'+id+'?date='+day
  const assign = await context.request.post('/api/'+link(other.id), {headers})
  assert(assign.ok())
  await open('today?date='+day,'day-plan',{date:day})
  const item = page.locator('.po-page .po-row').filter({ hasText:task.title })
  await item.waitFor(visible)
  assert.equal(await page.getByText(other.title).count(),0)
  for(const [method,label,expected] of [['POST','Add to my day',[other.id,task.id]],['DELETE','Remove from my day',[other.id]]]){
    // gloo may terminate an existing query string with an empty parameter.
    const [response] = await Promise.all([
      page.waitForResponse(r => {
        const url = new URL(r.url())
        return url.pathname === '/api/day-plan/tasks/' + task.id &&
          url.searchParams.get('date') === day && r.request().method() === method
      }),
      item.getByRole('button', { name: label, exact: true }).click(),
    ])
    assert(response.ok())
    const now = await get('day-plan?date='+day)
    assert.deepEqual(now.tasks.map(t=>t.id),expected)
  }
  await open('pipelines','runs',workspace)
  await ready('No results')
  const matrix = await open('deployments','projects/'+project_id+'/deployment-matrix')
  assert.equal(matrix[0].environment.id, environment.id)
  await ready(matrix[0].latest_deployment.version)
  await open('triggers','event-triggers',{project_id})
  const row = page.locator('.po-row').filter({hasText:trigger.name})
  await row.waitFor(visible)
  assert.equal(await page.getByText('Foreign trigger').count(),0)
  for(const enabled of [true,false]){
    const method = enabled ? 'enable' : 'disable'
    const written = page.waitForResponse(r => r.url().endsWith('/event-triggers/'+trigger.id+'/'+method))
    await row.getByRole('button',{name:enabled?'Enable':'Disable',exact:true}).click()
    assert((await written).ok())
    const actual = await get('event-triggers?project_id='+project_id)
    assert.equal(actual.find(t=>t.id===trigger.id).enabled, enabled)
    await row.getByRole('button',{name:enabled?'Disable':'Enable',exact:true}).waitFor(visible)
  }
  const sharing = await open('sharing','projects/ws-proof/sharing')
  assert.equal(sharing.enabled,false)
  await ready(sharing.policy.mode)
  const arch = await open('architecture','code/architecture',workspace)
  assert(arch.total_files>=1)
  await ready(arch.languages[0].language)
  const search = await open('code?q=rehearsal_symbol','code/search',{...workspace,q:'rehearsal_symbol'})
  assert(search.hits.length)
  await ready(search.hits[0].document.path)
  const config = await open('neural-routing','neural-routing/status')
  await ready(config.mode+' ·')
  const servers = await open('mcp-federation','mcp-federation/servers')
  await ready(servers.length?servers[0].display_name:'No results')
  await open('admin','admin/backfill-embeddings/status')
  await ready('Ws Proof')
  await page.locator('.po-page .po-row-title').filter({hasText:/^idle$/}).nth(1).waitFor(visible)
  assert.deepEqual(errors,[])
  assert(scripts.size && [...scripts].every(p=>p.startsWith('/next/')))
  console.log(JSON.stringify({checked,project_id,trigger:trigger.id,plan:plan.id,files:arch.total_files,scripts:[...scripts]}))
}
;(async()=>{
  const browser=await chromium.launch({headless:true})
  try{await run(browser)}finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
