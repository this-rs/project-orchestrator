// Negative controls for the browser test. No server, credentials or Playwright required.
const test = require('node:test')
const assert = require('node:assert/strict')
const { checkWrites, readBack, expected } = require('./projects-upgrade.cjs')

const ids = { workspace: 'w', project: 'p', own: 'm', release: 'r', shared: 's' }
const ws = '/api/workspaces/upgrade-check'
const list = ws + '/objectives?limit=1&'
const published = '2029-01-01T10:00:00Z'

function snapshot(edited) {
  const { project, own, shared, release } = expected(ids, edited)
  const page = (item, total = 1) => ({ total, items: [{ id: item.id, title: item.title }] })
  return {
    [ws + '/projects']: [project],
    '/api/projects/proof-project': project,
    '/api/milestones/m': { milestone: own },
    '/api/workspace-milestones/s': shared,
    '/api/releases/r': { release: { ...release, released_at: edited ? published : null } },
    [list + 'offset=0']: page(shared, 2),
    [list + 'offset=1']: page(own, 2),
    [list + 'of=workspace']: page(shared),
    [list + 'project_id=p']: page(own)
  }
}

test('reads before and after the edit, independent of mixed list ordering', async () => {
  const before = snapshot(false)
  before['/api/workspace-milestones/s'].target_date = '2030-01-02T00:00:00+00:00'
  assert.equal(await readBack(path => before[path], ids, false), null)
  const after = snapshot(true)
  assert.equal(await readBack(path => after[path], ids, true), published)
  await assert.rejects(readBack(path => before[path], ids, true), assert.AssertionError)
})

for (const [problem, change] of [
  ['lost membership', data => { data[ws + '/projects'] = [] }],
  ['missing edit', data => { data['/api/projects/proof-project'].description = 'Dossier avant' }],
  ['another project', data => { data['/api/milestones/m'].milestone.project_id = 'p2' }],
  ['lost tags', data => { data['/api/workspace-milestones/s'].tags = [] }],
  ['uncleared date', data => { data['/api/milestones/m'].milestone.target_date = '2030-01-02' }],
  ['stale release', data => { data['/api/releases/r'].release.status = 'planned' }],
  ['missing release time', data => { data['/api/releases/r'].release.released_at = null }],
  ['repeated page', data => { data[list + 'offset=1'] = data[list + 'offset=0'] }],
  ['filter leakage', data => { data[list + 'of=workspace'] = data[list + 'project_id=p'] }]
]) {
  test('rejects ' + problem, async () => {
    const data = snapshot(true)
    change(data)
    await assert.rejects(readBack(path => data[path], ids, true), assert.AssertionError)
  })
}

test('detects an omitted, duplicated or misdirected browser write', () => {
  const writes = [
    'POST /api/projects', 'POST ' + ws + '/projects',
    'POST /api/projects/p/milestones', 'POST /api/projects/p/releases', 'POST ' + ws + '/milestones',
    'PATCH /api/projects/proof-project', 'PATCH /api/releases/r',
    'PATCH /api/milestones/m', 'PATCH /api/workspace-milestones/s'
  ]
  checkWrites(writes, ids)
  assert.throws(() => checkWrites(writes.slice(1), ids), assert.AssertionError)
  assert.throws(() => checkWrites(writes.concat(writes[8]), ids), assert.AssertionError)
  writes[7] = 'PATCH /api/milestones/s'
  assert.throws(() => checkWrites(writes, ids), assert.AssertionError)
})
