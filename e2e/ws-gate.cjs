const assert = require('node:assert/strict')

function installGate(page) {
  const gate={lose:false, types:new Set(['note']), dropped:0, signals:0, auth:0,
    connections:new Set(), delivered:0, ids:new Set(), checkpoints:0, errors:[]}
  const pending = new Set()
  const snapshot = request => {
    const url = new URL(request.url())
    return request.method() === 'GET' && url.pathname === '/api/notes' &&
      url.searchParams.get('snapshot') === 'true'
  }
  page.on('request', request => { if (snapshot(request)) pending.add(request) })
  for (const event of ['requestfailed', 'requestfinished']) {
    page.on(event, request => pending.delete(request))
  }
  gate.idle = () => !gate.lose && gate.checkpoints > 0 && pending.size === 0
  // A read already in flight at auth_ok could otherwise deliver the new
  // contents without recovery. Check when the read starts AND what it returns.
  gate.recover = async (slug, id, content, other = []) => {
    const expected = [{id, content}, ...other]
    assert(gate.lose && expected.every(n => gate.ids.has(n.id)), 'write was not dropped')
    assert.equal(gate.connections.size, 1)
    const sequence = [...gate.connections][0].last
    const before = gate.checkpoints
    const next = page.waitForRequest(request => {
      if (!snapshot(request)) return false
      const params = new URL(request.url()).searchParams
      return gate.checkpoints > before && gate.checkpoint === sequence &&
        params.get('workspace_slug') === slug && Number(params.get('offset')) === 0
    }, { timeout: 45000 })
    gate.lose = false
    const response = await (await next).response()
    assert(response?.ok(), 'missing post-checkpoint snapshot')
    assert.equal(await response.finished(), null)
    const { items, revision } = await response.json()
    assert(revision && expected.every(wanted =>
      items.some(n => n.id === wanted.id && n.content === wanted.content)),
      'recovery snapshot did not include the expected change')
    return sequence
  }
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

module.exports = { installGate }
