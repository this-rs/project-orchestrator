/* Run against a disposable, *real* Obrain instance with two clients served
   by the same origin. Drop real frames in Chromium, delay real reads, inject
   explicit missed markers and one HTTP 503 per list. All business data comes
   from PO. The silent tail case injects no marker. See convergence.md. */
const assert = require('node:assert/strict')
const { chromium, request } = require('playwright')
const { randomUUID } = require('node:crypto')
const execFile = require('node:util').promisify(require('node:child_process').execFile)
const { setTimeout: sleep } = require('node:timers/promises')
const base = new URL(process.env.PO_TEST_URL || 'http://127.0.0.1:6600')
const slug = process.env.PO_TEST_WORKSPACE
const project = process.env.PO_TEST_PROJECT
const run = 'wsproof-' + randomUUID().slice(0,8)
const timeout = Number(process.env.PO_TEST_TIMEOUT_MS || 45000)
const fail = msg => { throw new Error(msg) }
if (process.env.PO_ISOLATED_OBRAIN !== '1' || !slug || !project ||
    !['127.0.0.1','localhost','[::1]'].includes(base.hostname) ||
    !/^[0-9a-f-]{36}$/i.test(project)) {
  fail('Use a disposable local Obrain server with PO_ISOLATED_OBRAIN=1, PO_TEST_WORKSPACE and PO_TEST_PROJECT. Never use production.')
}
const scope = '/workspace/'+encodeURIComponent(slug)
const routes = { leptos: '/next'+scope+'/notes', react: scope+'/notes' }
const created = new Set()
const createdDecisions = new Set()
const createdWorkspaces = new Set()
let api, browser, context, bearer
const writes = new Map()
const evidence = []
const started = performance.now()
function record(item) {
  item.elapsedMs = Math.round(performance.now()-started)
  evidence.push(item)
  console.error(JSON.stringify(item))
}
async function call(method, path, data, allowed = [200,201,204]) {
  const res = await api.fetch(new URL(path,base).href, {
    method, data, headers: bearer ? {Authorization:'Bearer '+bearer} : {}
  })
  const raw = await res.text()
  assert(allowed.includes(res.status()), method+' '+path+' '+res.status()+' '+raw.slice(0,500))
  return raw && res.status() < 400 ? JSON.parse(raw) : null
}
function listPath(offset,limit,filter={}) {
  return '/api/notes?'+new URLSearchParams({workspace_slug:slug,snapshot:'true',offset:String(offset),limit:String(limit),...filter})
}
const signature = n => ({id:n.id, content:n.content, status:n.status, note_type:n.note_type, tags:n.tags || []})
async function snapshot(filter={}) {
  let total, revision, out=[]
  for(let offset=0;;) {
    const page = await call('GET',listPath(offset,100,filter))
    assert.equal(typeof page.revision,'string','Obrain snapshot revision missing')
    assert(page.revision.trim().length>0,'empty revision')
    assert.equal(page.offset,offset,'wrong offset')
    if(total === undefined){total=page.total; revision=page.revision}
    assert.equal(page.revision,revision,'oracle: projection changed during scan')
    assert.equal(page.total,total,'oracle: count changed during scan')
    assert.equal(page.items.length,Math.min(100,total-offset),'oracle: short page')
    out.push(...page.items.map(signature))
    offset+=page.items.length
    if(offset===total) break
  }
  assert.equal(new Set(out.map(n=>n.id)).size,total,'oracle duplicate IDs')
  return {total,revision,rows:out}
}
async function stable(filter={}) {
  return eventually('two identical full API scans',async()=>{
    const a=await snapshot(filter), b=await snapshot(filter)
    assert.deepEqual(a,b);return b
  })
}
async function eventually(label,fn,ms=timeout) {
  const deadline=Date.now()+ms; let err
  while(Date.now()<deadline) {
    try{return await fn()}catch(e){err=e;await sleep(150)}
  }
  throw new Error(label+': '+err?.stack)
}
async function parallel(items, fn, limit=8){
  let i=0
  const results=await Promise.allSettled(Array.from({length:Math.min(limit,items.length)},async()=>{
    while(i<items.length){const value=items[i++];await fn(value)}
  }))
  const failure=results.find(r=>r.status==='rejected')
  if(failure) throw failure.reason
}
async function create(i,kind='gotcha') {
  const n=await call('POST','/api/notes',{project_id:project,note_type:kind,
    content:run+' record '+i+' version zero\nconvergence witness '+i,tags:[run]})
  created.add(n.id); writes.set(n.id,signature(n));return n
}
async function change(n, data) {
  await call('PATCH','/api/notes/'+n.id,data)
  const value=await call('GET','/api/notes/'+n.id)
  for(const [k,v] of Object.entries(data)) assert.deepEqual(value[k],v,'write ledger mismatch: '+k)
  writes.set(n.id,signature(value));return value
}
async function remove(n) {
  await call('DELETE','/api/notes/'+n.id)
  await call('GET','/api/notes/'+n.id,undefined,[404])
  writes.delete(n.id);created.delete(n.id)
}
async function checkLedger(filter={}) {
  const oracle=await stable(filter)
  const expected=[...writes.values()].filter(n=>Object.entries(filter).every(([k,v])=>n[k]===v))
  const byId=new Map(oracle.rows.map(n=>[n.id,n]))
  assert.deepEqual([...byId.keys()].sort(),expected.map(n=>n.id).sort(),'fixture contains foreign/missing notes')
  for(const n of expected) assert.deepEqual(byId.get(n.id),n,'Obrain data differs from confirmed operations')
  return oracle
}
function installGate(page) {
  const gate={lose:false, types:new Set(['note']), dropped:0, signals:0, auth:0,
    connections:new Set(), delivered:0, ids:new Set(), checkpoints:0, errors:[]}
  gate.ready=page.routeWebSocket(/\/ws\/events(?:\?|$)/, client=>{
    const server=client.connectToServer()
    const pair={client,server,ready:false,last:'0'};gate.connections.add(pair)
    if(new URL(client.url()).searchParams.get('continuity')!=='1')gate.errors.push('continuity=1 missing')
    server.onMessage(msg=>{
      let data
      try{data=JSON.parse(String(msg))}catch{client.send(msg);return}
      if(data.type==='auth_ok'){
        if(!data.features?.includes('continuity_v1'))gate.errors.push('continuity_v1 missing from auth_ok')
        gate.auth++;pair.ready=true
      }
      if(data.kind==='checkpoint'){
        if(data.stream_seq!==pair.last) gate.errors.push('checkpoint did not echo the last data sequence')
        if(gate.lose)return
        gate.checkpoints++
        gate.checkpoint=data.stream_seq
      } else if(data.entity_type || data.kind==='missed'){
        if(data.stream_seq!==String(BigInt(pair.last)+1n)){
          gate.errors.push('unsequenced or nonconsecutive upstream data')
          return
        }
        pair.last=data.stream_seq
        if(gate.lose){
          if(gate.types.has(data.entity_type)){gate.dropped++;gate.ids.add(data.entity_id)}
          return
        }
        gate.delivered++
      }
      client.send(msg)
    })
    client.onClose(()=>{gate.connections.delete(pair);server.close()})
    server.onClose(()=>{gate.connections.delete(pair);client.close()})
  })
  gate.miss=()=>{
    assert(gate.dropped>0,'no actual WS event was dropped')
    const targets=[...gate.connections].filter(p=>p.ready)
    assert.equal(targets.length,1,'expected one authenticated WS per screen')
    assert.equal(gate.auth,gate.epoch,'socket reconnected during a loss')
    for(const {client,last} of targets) client.send(JSON.stringify({kind:'missed',stream_seq:last,count:gate.dropped}))
    gate.signals++;gate.lose=false
  }
  return gate
}
let pages=[]
async function open(which, path=routes[which]){
  const page=await context.newPage()
  const errors=[]
  page.on('pageerror', e=>errors.push(String(e)))
  const gate=installGate(page);await gate.ready
  if(process.env.PO_TEST_DIAGNOSTICS==='1'){
    page.on('pageerror',error=>console.error(which, error.message))
    page.on('response',response=>{
      if(!response.ok()) console.error(which, response.status(), new URL(response.url()).pathname)
    })
  }
  const windows=[]
  page.on('response',response=>{
    const url=new URL(response.url())
    if(url.pathname!=='/api/notes' || response.request().method()!=='GET' || !response.ok())return
    const params=url.searchParams
    if(params.get('snapshot')==='true' && params.get('workspace_slug')===slug){
      windows.push({offset:Number(params.get('offset')),limit:Number(params.get('limit'))})
    }
  })
  await page.goto(new URL(path,base).href)
  await eventually(which+' WS auth',async()=>assert(gate.auth>0,which+' did not subscribe on '+new URL(page.url()).pathname))
  assert.deepEqual(gate.errors,[])
  assert.equal(new URL(page.url()).pathname,path.split('?')[0],'frontend redirected to other screen')
  pages.push({page,gate,which,errors,windows})
  return pages.at(-1)
}
async function dom(p){
  const anchors=p.which==='leptos' ? '.po-rows > li .po-row-link' : 'ul li a[href*="/notes/"]'
  const rows=await p.page.locator(anchors).evaluateAll((as)=>as.map(a=>({
    href:a.getAttribute('href'), title:a.textContent.trim(), row:a.closest('li')?.innerText || '', labels:[...a.closest('li').querySelectorAll('[aria-label]')].map(el=>el.getAttribute('aria-label'))
  })))
  return rows.filter(r=>/\/notes\/[0-9a-f-]{36}(?:$|[?#])/i.test(r.href)).map(r=>({id:r.href.match(/\/notes\/([0-9a-f-]{36})/i)[1],title:r.title,row:r.row,labels:r.labels}))
}
async function loadDepth(p, min) {
  await eventually('load '+min+' notes',async()=>{
    const rows=await dom(p)
    if(rows.length<min) {
      if(p.which==='leptos'){
        const more=p.page.locator('.po-more')
        if(await more.count()) await more.click({timeout:2000})
      }else{
        const a=p.page.locator('ul li a[href*="/notes/"]').last()
        if(await a.count()) await a.scrollIntoViewIfNeeded({timeout:2000})
      }
    }
    assert(rows.length>=min,'only '+rows.length+' rows');return rows
  })
}
async function assertList(p,oracle,min=1,{exactWord=null,semantic=false}={}){
  return eventually(p.which+' exact DOM oracle',async()=>{
    const actual=await dom(p)
    const source=exactWord?oracle.rows.filter(n=>n.content.toLowerCase().includes(exactWord)||n.tags.some(t=>t.includes(exactWord))):oracle.rows
    assert(actual.length>=Math.min(min,source.length),'prefix depth shrank: '+actual.length)
    assert.equal(new Set(actual.map(n=>n.id)).size,actual.length,'duplicate DOM rows')
    const expected=source.slice(0,actual.length)
    assert.deepEqual(actual.map(n=>n.id), expected.map(n=>n.id),'ordered IDs differ')
    assert.deepEqual(actual.map(n=>n.title),expected.map(n=>n.content.split('\n')[0]),'stale title')
    for(let i=0;i<actual.length;i++){
      const preview=expected[i].content.split('\n')[1]
      if(preview) assert(actual[i].row.includes(preview),'stale preview '+actual[i].id)
      const facts=actual[i].row.toLowerCase().replace(/\s+/g,' ')
      for(const tag of expected[i].tags.slice(0,3)) assert(facts.includes('#'+tag.toLowerCase()),'stale tag '+tag)
      const status=expected[i].status.replaceAll('_',' ')
      assert(actual[i].labels.some(s=>s.toLowerCase().startsWith('status: '+status)) || facts.includes(status),'wrong status '+status)
      assert(facts.includes(expected[i].note_type),'wrong note type '+expected[i].note_type)
    }
    if(!semantic) {
      const selector=p.which==='leptos'?'.po-page-count':'h1 > span.tabular-nums'
      const total=await p.page.locator(selector).textContent({timeout:2000})
      assert.equal(Number(total.trim()),oracle.total,'DOM total differs')
    }
    assert.deepEqual(p.errors,[],'uncaught browser errors')
    assert.deepEqual(p.gate.errors,[],'WS contract violation')
    return actual
  })
}
function lose(ps,types=['note']){
  for(const {gate} of ps){
    gate.epoch=gate.auth;gate.dropped=0;gate.ids.clear();gate.types=new Set(types);gate.lose=true
  }
}
async function observedLoss(ps,id){
  for(const p of ps)await eventually(p.which+' dropped CRUD frame',async()=>{
    assert.deepEqual(p.gate.errors,[])
    assert(p.gate.dropped>0)
    if(id)assert(p.gate.ids.has(id),'targeted event was not dropped')
  })
}
function notify(ps){for(const p of ps)p.gate.miss()}

async function hold(p, predicate, beforeRequest=false) {
  let held=false,release,ready,done
  const arrived=new Promise(resolve=>{ready=resolve})
  const wait=new Promise(resolve=>{release=resolve})
  const finished=new Promise(resolve=>{done=resolve})
  const pattern=/\/api\/notes\?/
  const handler=async route=>{
    const url=new URL(route.request().url())
    if(held || url.searchParams.get('snapshot')!=='true' || !predicate(url))return route.continue()
    held=true
    try{
      const response=beforeRequest?null:await route.fetch()
      if(response)assert(response.ok(),'held request failed')
      ready()
      await wait
      if(response)await route.fulfill({response})
      else await route.continue()
      done()
    }catch(error){ready(error);done(error);await route.abort().catch(()=>{})}
  }
  await p.page.route(pattern,handler)
  return {
    reached:async()=>{
      let timer
      try {
        const deadline=new Promise((_,reject)=>{timer=setTimeout(()=>reject(new Error(p.which+' expected held request')),timeout)})
        const error=await Promise.race([arrived,deadline])
        if(error)throw error
      }finally{clearTimeout(timer)}
    },
    release:async()=>{
      // Disabling interception can resume a paused Chromium request. Wait
      // until our original response has been delivered before unregistering.
      release()
      try {
        if(held){const error=await finished;if(error)throw error}
      } finally {
        await p.page.unroute(pattern,handler)
      }
    }
  }
}
async function ensureDetail(p,n){
  await eventually(p.which+' detail '+n.id,async()=>{
    const h=p.page.locator('h1').last()
    assert.equal((await h.textContent({timeout:2000})).trim(),n.content.split('\n')[0])
    assert((await p.page.locator('body').innerText()).includes(n.content.split('\n')[1]))
  })
}
async function ensureDeleted(p,n){
  await eventually(p.which+' detail no longer exists',async()=>{
    const body=await p.page.locator('body').innerText()
    assert(!body.includes(n.content.split('\n')[0]),'deleted detail still shown')
    assert(/not found|no longer|does not exist|introuvable|n.existe plus/i.test(body),'no explicit not-found state')
  })
}
async function runTests(){
  api=await request.newContext({baseURL:base.href})
  browser=await chromium.launch({headless:true, ...(process.env.PO_CHROMIUM?{executablePath:process.env.PO_CHROMIUM}:{})})
  context=await browser.newContext({locale:'en-US',viewport:{width:1250,height:800}})
  const providers=await call('GET','/auth/providers')
  if(providers.auth_required){
    const data={email:process.env.PO_TEST_EMAIL,password:process.env.PO_TEST_PASSWORD}
    assert(data.email&&data.password,'disposable test account required')
    const res=await context.request.post(new URL('/auth/login',base).href,{data})
    assert(res.ok(),'login failed')
    bearer=(await res.json()).token;assert(bearer)
  }
  const projects=await call('GET','/api/workspaces/'+encodeURIComponent(slug)+'/projects')
  assert(projects.some(p=>p.id===project),'test project not in workspace')
  assert.equal((await snapshot()).total,0,'required empty test workspace; refusing to mutate existing notes')
  const seeds=[]
  await parallel(Array.from({length:260},(_,i)=>i),async i=>seeds.push(await create(i,i%3===0?'tip':'gotcha')))
  let oracle=await checkLedger()
  // Target rows visible in both first pages, independent of write order.
  seeds.splice(0,seeds.length,...oracle.rows)
  const plain=await call('GET','/api/notes?'+new URLSearchParams({workspace_slug:slug,limit:'100',offset:'0'}))
  assert(!Object.hasOwn(plain,'revision'),'legacy response shape changed')
  assert.deepEqual(plain.items.map(signature),oracle.rows.slice(0,100))
  record({case:'legacy REST / matching snapshot projection',total:oracle.total,revision:oracle.revision})
  const peer=process.env.PO_LEPTOS_ONLY==='1'?'leptos':'react'
  const l=await open('leptos'), r=await open(peer)
  const target=seeds[0]
  const dl=await open('leptos',routes.leptos+'/'+target.id)
  const dr=await open(peer,routes[peer]+'/'+target.id)
  await ensureDetail(dl,target);await ensureDetail(dr,target)
  await loadDepth(l,150);await loadDepth(r,150)
  oracle=await checkLedger()
  const priorDepth=(await assertList(l,oracle,150)).length
  const peerDepth=(await assertList(r,oracle,150)).length
  for(const p of [l,r]) assert(p.windows.some(w=>w.offset>=100),p.which+' did not request snapshot pagination')
  record({case:'two clients read snapshot windows',clients:[l.which,r.which],depth:[priorDepth,peerDepth],total:oracle.total})
  // Wave 1. Mutations from independent concurrent HTTP requests, no delivery.
  lose(pages)
  const changed=await Promise.all([
    change(target,{content:run+' detail version one\nnew detail witness one',status:'needs_review'}),
    remove(seeds[1]), remove(seeds[2]), create('new-a'),create('new-b','tip'),
    change(seeds[3],{status:'needs_review'})
  ])
  await observedLoss(pages,target.id)
  for(const p of [dl,dr]){
    const stale=await p.page.locator('h1').last().textContent()
    assert.equal(stale.trim(),target.content.split('\n')[0],p.which+' detail unexpectedly refreshed')
  }
  // Hold a response from the OLD repair. A second loss must supersede it.
  const held=await Promise.all([l,r].map(p=>hold(p,u=>Number(u.searchParams.get('offset'))>=100)))
  try {
    notify(pages)
    await Promise.all(held.map(h=>h.reached()))
    await ensureDetail(dl,changed[0]);await ensureDetail(dr,changed[0])
    lose(pages)
    await Promise.all([
      change(seeds[4],{content:run+' changed wave two\nwave two preview'}),
      change(seeds[5],{status:'needs_review'}), remove(seeds[6]), create('new-c'), remove(changed[0])
    ])
    await observedLoss(pages,target.id)
    notify(pages)
    oracle=await checkLedger()
    await assertList(l,oracle,priorDepth);await assertList(r,oracle,peerDepth)
    await ensureDeleted(dl,changed[0]);await ensureDeleted(dr,changed[0])
  }finally{await Promise.all(held.map(h=>h.release()))}
  await sleep(600)
  await assertList(l,oracle,priorDepth);await assertList(r,oracle,peerDepth)
  record({case:'repeated loss / old response / deletes / parallel writes',depth:priorDepth,total:oracle.total})
  // The next page sees a new revision with identical total. Keep all later
  // events and checkpoints withheld. Only HTTP coherence can repair this.
  const lists=[l,r]
  const first=oracle.rows[0]
  const barriers=await Promise.all(lists.map(p=>hold(p,u=>Number(u.searchParams.get('offset'))>=100,true)))
  const starts=lists.map(p=>p.windows.length)
  try {
    lose(lists)
    await change(first,{content:run+' mixed old\nold first page'})
    await observedLoss(lists,first.id)
    notify(lists)
    await Promise.all(barriers.map(b=>b.reached()))
    const earlier=await checkLedger()
    lose(lists)
    await change(first,{content:run+' mixed final\nnew first page'})
    await observedLoss(lists,first.id)
    oracle=await checkLedger()
    assert.equal(earlier.total,oracle.total)
    assert.notEqual(earlier.revision,oracle.revision,'same-size mutation did not change revision')
  }finally{await Promise.all(barriers.map(b=>b.release()))}
  await assertList(l,oracle,priorDepth);await assertList(r,oracle,peerDepth)
  lists.forEach((p,i)=>{
    const offsets=p.windows.slice(starts[i]).map(w=>w.offset)
    assert(offsets.indexOf(100)>offsets.indexOf(0) && offsets.indexOf(0)>=0 && offsets.lastIndexOf(0)>offsets.indexOf(100),'did not restart at zero: '+offsets)
    assert.equal(p.gate.auth,p.gate.epoch)
  })
  record({case:'equal count / different revisions / HTTP-only restart',offsets:lists.map((p,i)=>p.windows.slice(starts[i]).map(w=>w.offset))})
  // Drop a final update, then forward only the real checkpoint. No missed
  // message, socket reopen, extra CRUD, reload, or user action may help.
  lose(lists)
  const silent=oracle.rows[0]
  await change(silent,{content:run+' silent tail\ncheckpoint witness'})
  await observedLoss(lists,silent.id)
  const controls=lists.map(({gate})=>({auth:gate.auth,delivered:gate.delivered,signals:gate.signals,checkpoints:gate.checkpoints,last:[...gate.connections][0].last}))
  for(const p of lists) {
    assert.equal((await dom(p)).find(row=>row.id===silent.id).title,silent.content.split('\n')[0])
    p.gate.lose=false
  }
  oracle=await checkLedger()
  await eventually('real checkpoint advertised the lost tail',async()=>{
    lists.forEach(({gate},i)=>{
      assert(gate.checkpoints>controls[i].checkpoints)
      assert.equal(gate.checkpoint,controls[i].last)
    })
  })
  await assertList(l,oracle,priorDepth);await assertList(r,oracle,peerDepth)
  lists.forEach(({gate},i)=>{
    for(const field of ['auth','signals','delivered'])assert.equal(gate[field],controls[i][field])
  })
  record({case:'silent final loss / real checkpoints / zero injected markers',sequence:controls.map(c=>c.last)})
  if(process.env.PO_TEST_RESTART){
    lose(lists)
    const target=oracle.rows[0]
    await change(target,{content:run+' restart witness\nbefore server restart'})
    await observedLoss(lists,target.id)
    const epochs=lists.map(p=>p.gate.auth)
    await execFile(process.env.PO_TEST_RESTART,[],{timeout:190000})
    for(const p of lists) p.gate.lose=false
    await eventually('reauthentication after PO restart',async()=>{
      lists.forEach((p,i)=>assert(p.gate.auth>epochs[i]))
    })
    oracle=await checkLedger()
    await assertList(l,oracle,priorDepth);await assertList(r,oracle,peerDepth)
    record({case:'native PO process restart / persisted mutation / reauthentication',total:oracle.total})
  }
  // Wave 3, while a different filter is chosen on the same Leptos page.
  const filterPanel=l.page.locator('.po-filters button[aria-expanded]')
  if(await filterPanel.getAttribute('aria-expanded')==='false')await filterPanel.click()
  await l.page.locator('.po-filters select').nth(0).selectOption('gotcha')
  await l.page.locator('.po-filters select').nth(1).selectOption('active')
  const filter={note_type:'gotcha',status:'active'}
  let filtered=await checkLedger(filter)
  await assertList(l,filtered,50)
  lose([l,r])
  await Promise.all([
    change(seeds.find(n=>n.id!==target.id && writes.has(n.id) && n.note_type==='gotcha' && writes.get(n.id).status==='active'),{status:'needs_review'}),
    create('filtered-new','gotcha'),create('other-new','tip')
  ])
  await observedLoss([l,r]);notify([l,r])
  filtered=await checkLedger(filter)
  await assertList(l,filtered,50);await assertList(r,await checkLedger(),25)
  record({case:'filter membership / repeated losses / totals',total:filtered.total})
  // A filter change invalidates a held response even without a new CRUD frame.
  const old=await hold(l,u=>u.searchParams.get('note_type')==='tip')
  try{
    await l.page.locator('.po-filters select').nth(0).selectOption('tip')
    await old.reached()
    await l.page.locator('.po-filters select').nth(0).selectOption('gotcha')
    await assertList(l,filtered,50)
  }finally{await old.release()}
  await sleep(600);await assertList(l,filtered,50)
  record({case:'stale filter response discarded'})
  // Exact search is defined by the current UI as searching loaded notes only.
  // Search for a known seed that is in the already-loaded prefix.
  const selected=(await assertList(l,filtered,50))[0]
  const word=selected.title.toLowerCase()
  await l.page.locator('.po-mode').click()
  await l.page.locator('.po-search input').fill(word)
  await assertList(l,filtered,1,{exactWord:word})
  record({case:'exact text / in-memory prefix contract'})
  // Remain in exact mode while its matching note leaves the result.
  lose([l])
  const match=writes.get(selected.id)
  await change(match,{content:run+' no longer matches exact query\nchanged exact witness'})
  await observedLoss([l]);notify([l])
  await eventually('exact result removed after a gap',async()=>{
    assert.equal((await dom(l)).length,0)
    assert.equal(Number((await l.page.locator('.po-page-count').textContent()).trim()),(await stable(filter)).total)
  })
  record({case:'exact search removal after missed'})
  // Transient HTTP failure on the first repair, then automatic retry (no more writes).
  await l.page.locator('.po-search input').fill('')
  await eventually('clear search',async()=>assert((await dom(l)).length>1))
  const attempts=[0,0]
  const failures=lists.map((_,index)=>async route=>{
    const params=new URL(route.request().url()).searchParams
    if(params.get('snapshot')!=='true' || Number(params.get('offset'))!==0)return route.continue()
    if(!attempts[index]++)await route.fulfill({status:503,contentType:'application/json',body:'{"error":"injected once"}'})
    else await route.continue()
  })
  lose(lists)
  const retry=await create('retry','gotcha')
  await observedLoss(lists,retry.id)
  const listPattern=/\/api\/notes\?/
  await Promise.all(lists.map((p,i)=>p.page.route(listPattern,failures[i])))
  notify(lists)
  try {
    await assertList(l,await checkLedger(filter),50)
    await assertList(r,await checkLedger(),peerDepth)
    for(const n of attempts)assert(n>=2,'automatic retry not observed')
  } finally {
    await Promise.all(lists.map((p,i)=>p.page.unroute(listPattern,failures[i])))
  }
  record({case:'transient 503 on both clients / automatic retry without a new write',requests:attempts})
  // Semantic search is a separate capability on installations with an embedding index.
  // Stable consecutive queries are required; an empty search is not a pass.
  await l.page.locator('.po-filters select').nth(0).selectOption('')
  await l.page.locator('.po-filters select').nth(1).selectOption('')
  await assertList(l,await checkLedger(),50)
  if(process.env.PO_TEST_SEMANTIC==='1'){
    await l.page.locator('.po-mode').click()
    const query='convergence witness'
    const semanticPath='/api/notes/search-semantic?'+new URLSearchParams({query,workspace_slug:slug,limit:'20'})
    async function semanticOracle(){
      return eventually('stable nonempty semantic search',async()=>{
        const a=(await call('GET',semanticPath)).map(hit=>signature(hit.note))
        const b=(await call('GET',semanticPath)).map(hit=>signature(hit.note))
        assert(a.length>0,'semantic backend/index returned nothing')
        assert.deepEqual(a,b)
        return {total:a.length,rows:a}
      })
    }
    await l.page.locator('.po-search input').fill(query)
    let sem=await semanticOracle()
    await assertList(l,sem,sem.total,{semantic:true})
    const hit=sem.rows[0]
    lose([l]);await remove(hit);await observedLoss([l]);notify([l])
    sem=await semanticOracle()
    assert(!sem.rows.some(n=>n.id===hit.id),'deleted semantic hit')
    await assertList(l,sem,sem.total,{semantic:true})
    record({case:'semantic ranking / deleted hit after loss'})
  }
  // A real write workload, distinct from a synthetic broadcast burst.
  const burst=Number(process.env.PO_TEST_BURST || 1500)
  if(burst){
    assert(Number.isInteger(burst)&&burst>=1500)
    await l.page.locator('.po-search input').fill('')
    await eventually('exit search',async()=>assert((await dom(l)).length>1))
    oracle=await checkLedger()
    await assertList(l,oracle,50);await assertList(r,oracle,peerDepth)
    lose([l,r]);let issued=0
    const ids=[...writes.keys()]
    while(issued<burst) {
      const round=ids.slice(0,Math.min(ids.length,burst-issued))
      await parallel(round,async id=>change(writes.get(id),{tags:[run,'wave-'+issued]}))
      issued+=round.length
    }
    await eventually('large burst observed by both sockets',async()=>{
      assert(l.gate.dropped>=burst);assert(r.gate.dropped>=burst)
    })
    for(const p of lists) assert(!(await dom(p)).some(row=>row.row.includes('#wave-')),'tags refreshed before loss was reported')
    notify([l,r])
    oracle=await checkLedger()
    await assertList(l,oracle,50);await assertList(r,oracle,peerDepth)
    record({case:'real API burst / dropped CRUD',writes:burst,dropped:[l.gate.dropped,r.gate.dropped]})
  }
  // Existing Leptos screens are also consumers of Live::follow.
  const decisions='/api/decisions/search?'+new URLSearchParams({q:'*',limit:'100',workspace_slug:slug})
  assert.equal((await call('GET',decisions)).length,0,'decision fixture must be empty')
  const decisionPage=await open('leptos','/next'+scope+'/decisions')
  const decisionRows=async()=>decisionPage.page.locator('.po-rows > li .po-row-link').evaluateAll(as=>as.map(a=>({id:a.getAttribute('href').split('/').pop(),title:a.textContent.trim()})))
  const assertDecisions=async()=>eventually('decision list DOM parity',async()=>{
    const expected=(await call('GET',decisions)).map(d=>({id:d.id,title:d.description.split('\n')[0]}))
    const actual=await decisionRows()
    assert.equal(new Set(actual.map(d=>d.id)).size,actual.length)
    const byId=a=>a.sort((x,y)=>x.id.localeCompare(y.id))
    assert.deepEqual(byId(actual),byId(expected))
  })
  lose([decisionPage],['decision'])
  await call('POST','/api/decisions',{project_id:project,description:run+' decision',rationale:'fixture only',alternatives:['no change']})
  const d=(await call('GET',decisions)).find(d=>d.description===run+' decision')
  assert(d);createdDecisions.add(d.id)
  await observedLoss([decisionPage]);notify([decisionPage]);await assertDecisions()
  const dd=await open('leptos','/next'+scope+'/decisions/'+d.id)
  await eventually('decision detail',async()=>assert((await dd.page.locator('h1').last().textContent()).includes(d.description)))
  lose([decisionPage,dd],['decision'])
  await call('DELETE','/api/decisions/'+d.id);createdDecisions.delete(d.id)
  await observedLoss([decisionPage,dd]);notify([decisionPage,dd]);await assertDecisions()
  await eventually('removed decision detail',async()=>{
    assert(!(await dd.page.locator('body').innerText()).includes(d.description))
    assert(/not found|no longer|does not exist|introuvable/i.test(await dd.page.locator('body').innerText()))
  })
  record({case:'decision list and detail / creation and deletion'})
  // The standalone workspace picker used to have no Live at all.
  const wp=await open('leptos','/next/')
  const wsPath='/api/workspaces?limit=100&sort_by=name&sort_order=asc'
  const assertWorkspaces=async()=>eventually('workspace picker DOM parity',async()=>{
    const expected=(await call('GET',wsPath)).items.map(w=>({slug:w.slug,title:w.name}))
    const actual=await wp.page.locator('.po-rows > li .po-row-link').evaluateAll(as=>as.map(a=>({slug:decodeURIComponent(a.getAttribute('href').split('/')[3]),title:a.textContent.trim()})))
    assert.deepEqual(actual,expected)
  })
  await assertWorkspaces()
  lose([wp],['workspace'])
  await call('POST','/api/workspaces',{slug:run,name:run+' workspace'})
  createdWorkspaces.add(run)
  await observedLoss([wp]);notify([wp]);await assertWorkspaces()
  lose([wp],['workspace'])
  await call('DELETE','/api/workspaces/'+run);createdWorkspaces.delete(run)
  await observedLoss([wp]);notify([wp]);await assertWorkspaces()
  record({case:'standalone workspace picker / creation and deletion'})

  for(const p of pages){assert.deepEqual(p.errors,[]);assert.deepEqual(p.gate.errors,[])}
  const skipped=[]
  if(!process.env.PO_TEST_RESTART) skipped.push('restart')
  if(!burst) skipped.push('burst')
  if(process.env.PO_TEST_SEMANTIC!=='1') skipped.push('semantic')
  console.log(JSON.stringify({run,chromium:browser.version(),passed:evidence,skipped,ws:pages.map(({which,gate})=>({which,signals:gate.signals,auth:gate.auth}))},null,2))
}
runTests().catch(async e=>{
  console.error(e)
  process.exitCode=1
  if(process.env.PO_TEST_DIAGNOSTICS==='1'){
    for(const {page,which,errors,gate,windows} of pages){
      const body=await page.locator('body').innerText({timeout:1500}).catch(()=>'<closed>')
      console.error(which,{errors,stream:gate.errors,auth:gate.auth,windows:windows.slice(-8),body:body.slice(0,600)})
    }
  }
}).finally(async()=>{
  await browser?.close()
  // Cleanup only UUIDs created by this run, even on failure. Never delete existing data.
  if(api) for(const id of [...created])try{await call('DELETE','/api/notes/'+id,undefined,[200,204,404])}catch(e){console.error('cleanup issue',id,e);process.exitCode=1}
  if(api) for(const id of createdDecisions) try{await call('DELETE','/api/decisions/'+id,undefined,[200,204,404])}catch(e){console.error(e);process.exitCode=1}
  if(api) for(const ws of createdWorkspaces) try{await call('DELETE','/api/workspaces/'+ws,undefined,[200,204,404])}catch(e){console.error(e);process.exitCode=1}
  await api?.dispose()
})
