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

// A tool server: it needs a key, and says so on its error output before it stops.
const toolServerSource = `
if (process.env.REHEARSAL_KEY !== 'rehearsal-key') { console.error('REHEARSAL_KEY is wrong'); process.exit(3) }
const tool = (name, description) => ({ name, description, inputSchema: { type: 'object', properties: {} } })
const answers = {
  initialize: { protocolVersion: '2025-03-26', capabilities: { tools: {} }, serverInfo: { name: 'rehearsal' } },
  'tools/list': { tools: [tool('list_rehearsals', 'Lists the rehearsals.'), tool('delete_rehearsal', 'Deletes one.')] },
  'tools/call': { content: [{ type: 'text', text: 'none' }] },
}
console.log('starting')
require('node:readline').createInterface({ input: process.stdin }).on('line', line => {
  const { id, method } = JSON.parse(line)
  if (id === undefined) return
  console.log(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/message', params: { level: 'info', data: method } }))
  console.log(JSON.stringify({ jsonrpc: '2.0', id, result: answers[method] || {} }))
})
`

async function run(browser) {
  const context = await browser.newContext({ baseURL, locale: 'en-US' })
  const page = await context.newPage()
  const errors = [], checked = [], scripts = new Set()
  page.on('pageerror', e => errors.push(e.message))
  context.on('request', r => {
    const url = new URL(r.url())
    if (r.resourceType() === 'script' || url.pathname.startsWith('/assets/')) scripts.add(url.pathname)
  })
  await page.goto('/workspace/convergence/overview')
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
  await page.locator('.po-way').filter({hasText:'Ws Proof'}).getByRole('button',{name:'The tasks of “Release train”'}).click()
  await page.locator('.po-way-tasks').getByText('No tasks').waitFor(visible)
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
  // What only waits is offered; what was never accepted is not.
  const waits = await post('plans', {title:'Ready to go', description:'fixture', project_id})
  assert((await context.request.patch('/api/plans/'+waits.id, {headers, data:{status:'approved'}})).ok())
  await open('pipelines','runs',workspace)
  await ready('No runs yet')
  await page.getByRole('button', {name:'Start “Ready to go”', exact:true}).waitFor(visible)
  assert.equal(await page.locator('.po-page .po-row').filter({hasText:plan.title}).count(),0)
  const matrix = await open('deployments','projects/'+project_id+'/deployment-matrix')
  assert.equal(matrix[0].environment.id, environment.id)
  await ready(matrix[0].latest_deployment.version)
  await page.locator('.po-page .po-row').filter({hasText:environment.name}).locator('.po-row-link').click()
  await page.locator('.po-page h1').filter({hasText:environment.name}).waitFor(visible)
  await page.getByRole('button',{name:'Record a deployment',exact:true}).click()
  await page.locator('dialog[open]').getByLabel('Version',{exact:true}).fill('v22-rehearsal')
  await page.locator('dialog[open] button[type=submit]').click()
  await page.locator('.po-page .po-row').filter({hasText:'v22-rehearsal'}).waitFor(visible)
  // What was there before stays under it, and all of it was read.
  await page.locator('.po-page .po-row').filter({hasText:'v21-rehearsal'}).waitFor(visible)
  assert.equal(await page.locator('.po-more').count(),0)
  await open('triggers','event-triggers',workspace)
  const row = page.locator('.po-row').filter({hasText:trigger.name})
  await row.waitFor(visible)
  assert.equal(await page.getByText('Foreign trigger').count(),0)
  await row.getByRole('link',{name:'Starts '+protocol.name,exact:true}).waitFor(visible)
  const does = async (of, name) => {
    await of.locator('button[aria-haspopup=menu]').click()
    await page.getByRole('menuitem',{name,exact:true}).click()
  }
  for(const enabled of [true,false]){
    const method = enabled ? 'enable' : 'disable'
    const written = page.waitForResponse(r => r.url().endsWith('/event-triggers/'+trigger.id+'/'+method))
    await does(row, enabled?'Enable':'Disable')
    assert((await written).ok())
    const actual = await get('event-triggers?project_id='+project_id)
    assert.equal(actual.find(t=>t.id===trigger.id).enabled, enabled)
    await page.locator('.po-group').filter({has:page.getByRole('heading',{name:enabled?/^Enabled/:/^Disabled/})})
      .locator('.po-row').filter({hasText:trigger.name}).waitFor(visible)
  }
  // One is written: a task that is done, and what else is asked of it. Then it is written again.
  await page.getByRole('button',{name:'New trigger',exact:true}).click()
  const form = page.locator('dialog')
  await form.getByLabel('Name',{exact:true}).fill('After a task')
  await form.locator('select').filter({has:page.locator('option',{hasText:'Choose a protocol'})}).selectOption(protocol.id)
  await form.locator('textarea').fill('no sign')
  await form.locator('button[type=submit]').click()
  await form.getByText('“no sign” is not a condition',{exact:false}).waitFor(visible)
  await form.locator('textarea').fill('priority = 10, 20')
  await form.locator('button[type=submit]').click()
  const mine = page.locator('.po-row').filter({hasText:'After a task'})
  await mine.getByText('Task · Status changed → Completed',{exact:true}).waitFor(visible)
  await mine.getByText('priority = 10, 20',{exact:true}).waitFor(visible)
  const its = async () => (await get('event-triggers?workspace_slug=convergence')).find(t=>t.name.startsWith('After'))
  const made = await its()
  assert.deepEqual(made.payload_conditions,{new_status:'completed',priority:[10,20]})
  assert.deepEqual([made.entity_type_pattern,made.action_pattern,made.cooldown_secs,made.project_scope],['task','status_changed',60,null])
  await does(mine,'Edit')
  await form.getByLabel('Name',{exact:true}).fill('After a plan')
  await form.locator('select').first().selectOption('plan')
  await form.locator('textarea').fill('')
  await form.locator('button[type=submit]').click()
  await form.waitFor({state:'detached'})
  const now = await its()
  assert.deepEqual([now.name,now.entity_type_pattern,now.payload_conditions],['After a plan','plan',{new_status:'completed'}])
  const sharing = await open('sharing','projects/ws-proof/sharing')
  assert.equal(sharing.enabled,false)
  await ready(sharing.policy.mode)
  const base = await post('workspaces/convergence/components', {name:'Test base',component_type:'database'})
  const drawn = await open('architecture','workspaces/convergence/topology')
  assert(drawn.components.some(c=>c.component.id===base.id))
  await page.getByRole('button',{name:'Add a component',exact:true}).click()
  await page.locator('dialog[open]').getByLabel('Name',{exact:true}).fill('Test server')
  await page.locator('dialog[open] button[type=submit]').click()
  const one = page.locator('.po-system-one')
  await one.locator('header h2').filter({hasText:'Test server'}).waitFor(visible)
  const served = new URL(page.url()).searchParams.get('on')
  await post('components/'+served+'/dependencies',{depends_on_id:base.id,protocol:'file'}).catch(()=>{})
  // What needs it stops with it, and the drawing says so without being loaded again.
  await page.locator('.po-system-box').filter({hasText:'Test base'}).click()
  await one.getByText('1 component stops with it.').waitFor(visible)
  await page.locator('.po-system-box.is-stopped').filter({hasText:'Test server'}).waitFor(visible)
  const search = await open('code?q=rehearsal_symbol','code/search',{...workspace,q:'rehearsal_symbol'})
  assert(search.hits.length)
  const refused = []
  page.on('response', r => { if (r.status()>=400 && new URL(r.url()).pathname.startsWith('/api/')) refused.push(r.url()) })
  const holds = page.waitForResponse(r => new URL(r.url()).pathname.startsWith('/api/code/symbols/'))
  const history = page.waitForResponse(r => new URL(r.url()).pathname === '/api/files/history')
  await page.locator('.po-page .po-row').filter({hasText:'fixture.rs'}).locator('.po-row-link').click()
  assert.deepEqual((await (await holds).json()).functions.map(f=>f.name),['rehearsal_symbol'])
  assert.equal((await history).status(),200)
  await page.locator('.po-page h1').filter({hasText:'fixture.rs'}).waitFor(visible)
  await page.getByRole('button',{name:/rehearsal_symbol/}).click()
  await page.locator('dialog[open]').getByText('fn rehearsal_symbol',{exact:false}).waitFor(visible)
  await page.keyboard.press('Escape')
  assert.deepEqual(refused,[])
  const routing = await open('neural-routing','neural-routing/status')
  const turns = page.getByRole('switch',{name:'Neural routing',exact:true})
  await turns.waitFor(visible)
  assert.equal(await turns.getAttribute('aria-checked'),String(routing.enabled))
  await turns.click()
  await page.locator('[role=switch][aria-checked='+!routing.enabled+']').first().waitFor(visible)
  assert.equal((await get('neural-routing/status')).enabled,!routing.enabled)
  await page.getByRole('button',{name:'Edit',exact:true}).click()
  const compared = page.locator('dialog[open]').getByLabel('Conversations compared')
  const save = page.locator('dialog[open]').getByRole('button',{name:'Save',exact:true})
  await compared.fill('0')
  await save.click()
  await page.locator('dialog[open]').getByText('A whole number, at least 1.').waitFor(visible)
  await compared.fill('7')
  await save.click()
  await page.locator('dialog[open]').waitFor({state:'detached',timeout:30000})
  assert.equal((await get('neural-routing/config')).config.nn.top_k,7)
  // Plugged in the way its documentation says; when its program refuses to start, one reads why.
  const program = join(env.TMPDIR, 'tool-server.cjs')
  await writeFile(program, toolServerSource)
  assert.deepEqual(await open('mcp-federation','mcp-federation/servers'),[])
  await ready('No MCP servers yet')
  await page.getByRole('button',{name:'Connect server',exact:true}).first().click()
  const plug = page.locator('dialog[open]')
  const block = {command:process.execPath, args:[program], env:{REHEARSAL_KEY:'not-the-key'}}
  await plug.getByLabel('How to reach it').fill(JSON.stringify({mcpServers:{Rehearsal:block}}))
  const connect = plug.getByRole('button',{name:'Connect',exact:true})
  await connect.click()
  await plug.getByRole('alert').filter({hasText:'REHEARSAL_KEY is wrong'}).waitFor(visible)
  await plug.getByLabel('Value',{exact:true}).fill('rehearsal-key')
  await connect.click()
  await page.locator('.po-page h1').filter({hasText:'Rehearsal'}).waitFor(visible)
  await ready('list_rehearsals')
  const given = await get('mcp-federation/servers/rehearsal/tools')
  assert.deepEqual(given.map(t=>[t.name,t.refused_by]),[['list_rehearsals',null],['delete_rehearsal','allow_mutations']])
  assert.equal(given[0].profile.response_shape,'object')
  await page.locator('.po-page-does').getByRole('button',{name:'Actions'}).click()
  await page.getByRole('menuitem',{name:'Disconnect'}).click()
  await page.locator('dialog[open] .vw-bouton--danger').click()
  await ready('No MCP servers yet')
  await open('admin','admin/backfill-embeddings/status')
  await ready('Ws Proof')
  await page.locator('.po-page .po-row-title').filter({hasText:/^idle$/}).nth(1).waitFor(visible)
  assert.deepEqual(errors,[])
  assert(scripts.size && [...scripts].every(p=>p.startsWith('/next/')))
  console.log(JSON.stringify({checked,project_id,trigger:trigger.id,plan:plan.id,components:drawn.components.length,scripts:[...scripts]}))
}
;(async()=>{
  const browser=await chromium.launch({headless:true})
  try{await run(browser)}finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
