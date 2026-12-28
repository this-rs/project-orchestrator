'use strict'
// Additional independent expectations for the interactive PO forms.
// The legacy source IDs are stable keys, not current source locations.
const assert = require('node:assert/strict')
const { readFileSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')

const operations = {
  24: 'decisions.ts:34', 25: 'decisions.ts:45', 26: 'documents.ts:191', 40: 'notes.ts:38', 41: 'notes.ts:43', 42: 'notes.ts:62',
  52: 'plans.ts:39', 53: 'plans.ts:42', 83: 'tasks.ts:41', 84: 'tasks.ts:61',
  85: 'tasks.ts:64', 86: 'tasks.ts:80',
}
function projection(row, expected) {
  return Object.fromEntries(Object.keys(expected).map(k => [k, row[k]]))
}
function compare(row, expected) {
  const values = projection(row, expected)
  assert.deepEqual(values, expected)
  return values
}
function identified(response, expected) {
  assert.match(response.id, /^[a-f0-9-]{36}$/)
  return compare(response, { id: response.id, ...expected })
}
// Opening the dialog and populating its controlled fields can take two renders.
// Observe the exact value before any edit. Never fill in missing server data.
async function prefilled(input, expected) {
  const element = await input.elementHandle()
  await input.page().waitForFunction(
    ([node, value]) => node.isConnected && node.value === value,
    [element, expected],
    { timeout: 5000 },
  ).catch(error => {
    if (error.name !== 'TimeoutError') throw error
  })
  assert.equal(await input.inputValue(), expected, 'prefill ' + input.toString())
}
async function withField(input, value) {
  if (await input.evaluate(el => el.tagName === 'SELECT')) await input.selectOption(String(value))
  else await input.fill(String(value))
}

module.exports = async function additional({
  phase, plan, projects, report, read, api, call, screen, clients, button, field, exact, scope, directory,
}) {
  const ledger = join(directory, 'expanded-' + (phase === 'read-deleted' ? 'edited' : 'new') + '.json')
  const rows = phase === 'write' ? [] : JSON.parse(readFileSync(ledger, 'utf8'))
  const evidence = []
  report.additional = evidence
  const editing = phase === 'read-and-clear'
  const updated = phase === 'read-deleted'
  const historical = n => 'src/services/' + operations[n]
  function record(number, client, before, immediate, response) {
    evidence.push(structuredClone({ operation: historical(number), number, client, before, immediate, response }))
  }
  async function openMenu(page, title, action = 'Edit') {
    await button(page, 'Actions for ' + title).click()
    await page.getByRole('menuitem', exact(action)).click()
  }
  function dialog(page, name) {
    const root = page.getByRole('dialog', exact(name))
    return { root, save: root.locator('button[type="submit"]') }
  }
  async function choose(page, root, client, label, value, text) {
    if (client === 'leptos') await field(root, label).selectOption(value)
    else {
      await root.getByRole('combobox', exact(label)).click()
      await page.getByRole('option', exact(text)).click()
    }
  }
  async function done(root) {
    await root.waitFor({ state: 'hidden' })
  }
  async function planState(expected, members) {
    const path = '/api/plans/' + expected.id
    const observed = compare((await read(path)).plan, expected)
    const actual = (await read(path + '/project')).map(p => p.id).sort()
    assert.deepEqual(actual, members.slice().sort(), 'unexpected project membership change')
    return { ...observed, members: actual }
  }
  async function createPlan(client, project) {
    const values = {
      title: 'Linked plan ' + client, description: 'Owner ' + project.slug,
      priority: 3, project_id: project.id,
    }
    const before = (await read('/api/plans?workspace_slug=forms-proof')).items.map(p => p.title)
    assert(!before.includes(values.title))
    return screen(client, '/plans', async (page, submit) => {
      await button(page, 'New plan').first().click()
      const { root, save } = dialog(page, 'Create plan')
      await save.click()
      await root.getByText('Title is required', { exact: true }).waitFor()
      await field(root, 'Title').fill(values.title)
      await field(root, 'Description').fill(values.description)
      await withField(field(root, 'Priority'), values.priority)
      await choose(page, root, client, 'Project', project.id, project.name)
      const wire = client === 'leptos' ? { ...values, constraints: null } : values
      const response = await submit(save, 'POST', '/api/plans', wire, 200)
      await done(root)
      const created = identified(response, values)
      record(52, client, before, await planState(created, [project.id]), created)
      return created
    }, true)
  }
  async function editPlan(client, current, members, add) {
    const before = await planState(current, members)
    const fields = {
      title: current.title + (add ? ' linked' : ' retained'),
      description: add ? 'Two projects per plan' : '', priority: add ? 7 : 9,
    }
    const path = '/api/plans/' + current.id
    // Exercise both entry points. Blank on the list must not detach all links.
    await screen(client, add ? '/plans/' + current.id : '/plans?view=list', async (page, submit) => {
      await openMenu(page, current.title)
      const { root, save } = dialog(page, 'Edit plan')
      await prefilled(field(root, 'Title'), current.title)
      await field(root, 'Title').fill(fields.title)
      await field(root, 'Description').fill(fields.description)
      await withField(field(root, 'Priority'), fields.priority)
      if (add) {
        await choose(page, root, client, 'Add / select default project', add.id, add.name + ' (' + add.slug + ')')
      }
      const wire = client === 'leptos' ? { ...fields, status: null } : fields
      // One click sends PATCH then, only on an explicit choice, PUT.
      const writes = [submit(save, 'PATCH', path, wire, 204)]
      if (add) writes.push(submit(null, 'PUT', path + '/project', { project_id: add.id }, 204))
      await Promise.all(writes)
      await done(root)
    })
    const changed = { ...current, ...fields, project_id: add ? add.id : current.project_id }
    if (add) members.push(add.id)
    record(53, client, before, await planState(changed, members), null)
    return changed
  }

  async function editTask(client, task) {
    const path = '/api/tasks/' + task.id
    const before = compare((await read(path)).task, task)
    const values = {
      title: task.title + ' edited', description: 'Verify the assigned project',
      priority: 8, estimated_complexity: 6, tags: [],
    }
    await screen(client, '/tasks/' + task.id, async (page, submit) => {
      await openMenu(page, task.title)
      const { root, save } = dialog(page, client === 'react' ? 'Edit task' : 'Edit Task')
      await prefilled(field(root, 'Title'), task.title)
      await prefilled(field(root, 'Tags'), task.tags.join(', '))
      await field(root, 'Title').fill(values.title)
      await field(root, 'Description').fill(values.description)
      await field(root, 'Tags').fill('')
      await withField(field(root, 'Priority'), values.priority)
      await withField(field(root, 'Est. Complexity'), values.estimated_complexity)
      const wire = client === 'react' ? values : { ...values, status: null, assigned_to: null,
        acceptance_criteria: null, affected_files: null, actual_complexity: null, due_date: null,
        estimated_minutes: null }
      await submit(save, 'PATCH', path, wire, 204)
      await done(root)
    })
    Object.assign(task, values)
    record(83, client, before, compare((await read(path)).task, task), null)
  }

  async function taskChild(client, task, kind) {
    const step = kind === 'steps'
    const name = step ? 'Add step' : 'Add decision'
    const values = step
      ? { description: 'Review ' + client, verification: 'Check the graph ' + client }
      : { description: 'Choice ' + client, rationale: 'Shared plan with project routing',
          alternatives: ['local', 'global'], chosen_option: 'global' }
    const path = '/api/tasks/' + task.id
    const before = (await read(path))[kind]
    assert.deepEqual(before, [])
    return screen(client, '/tasks/' + task.id, async (page, submit) => {
      await button(page, name).click()
      const { root, save } = dialog(page, name)
      await save.click()
      await root.getByText('Description is required', { exact: true }).waitFor()
      await field(root, 'Description').fill(values.description)
      if (step) await field(root, 'Verification').fill(values.verification)
      else {
        await field(root, 'Rationale').fill(values.rationale)
        await field(root, 'Alternatives').fill(values.alternatives.join(', '))
        await field(root, 'Chosen option').fill(values.chosen_option)
      }
      const response = await submit(save, 'POST', path + '/' + kind, values, 200)
      await done(root)
      const child = identified(response, values)
      const immediate = compare(await read('/api/' + kind + '/' + child.id), child)
      assert.deepEqual((await read(path))[kind].map(item => item.id), [child.id])
      record(step ? 84 : 86, client, before, immediate, child)
      return child
    })
  }
  async function editStep(client, task, step) {
    const path = '/api/steps/' + step.id
    const before = compare(await read(path), step)
    const listed = await read('/api/tasks/' + task.id + '/steps')
    assert.equal(listed.length, 1)
    compare(listed[0], step)
    const values = { description: step.description + ' revised', verification: '' }
    await screen(client, '/tasks/' + task.id + '?view=list', async (page, submit) => {
      // This fixture has exactly one step. React includes its ordinal in the menu name.
      await openMenu(page, client === 'react' ? 'Step 1: ' + step.description : step.description)
      const { root, save } = dialog(page, 'Edit step')
      await prefilled(field(root, 'Description'), step.description)
      await prefilled(field(root, 'Verification'), step.verification)
      await field(root, 'Description').fill(values.description)
      await field(root, 'Verification').fill(values.verification)
      const wire = client === 'react' ? values : { ...values, status: null }
      await submit(save, 'PATCH', path, wire, 204)
      await done(root)
    })
    Object.assign(step, values, { verification: null })
    record(85, client, before, compare(await read(path), step), null)
  }

  async function affectsFile(client, project, decision) {
    const path = '/api/decisions/' + decision.id + '/affects'
    const before = await read(path)
    assert.deepEqual(before, [])
    const link = { entity_type: 'File', entity_id: join(directory, project.slug, 'src/lib.rs'),
      impact_description: 'Check the file in ' + project.slug }
    await screen(client, '/decisions/' + decision.id, async (page, submit) => {
      await button(page, 'Add').first().click()
      const { root, save } = dialog(page, 'Add affected entity')
      await save.click()
      await root.getByText('Required', { exact: true }).waitFor()
      await field(root, 'Entity').fill(link.entity_id)
      await field(root, 'Impact').fill(link.impact_description)
      await submit(save, 'POST', path, link, 204)
      await done(root)
    })
    const links = await read(path)
    assert.equal(links.length, 1)
    record(25, client, before, [compare(links[0], link)], null)
    return link
  }

  async function editDecision(client, decision) {
    const path = '/api/decisions/' + decision.id
    const before = compare(await read(path), decision)
    const wire = { description: decision.description + ' revised', rationale: 'Decision needs review', chosen_option: '' }
    await screen(client, '/decisions/' + decision.id, async (page, submit) => {
      await openMenu(page, decision.description)
      const { root, save } = dialog(page, 'Edit decision')
      await prefilled(field(root, 'Chosen option'), decision.chosen_option)
      await field(root, 'Description').fill(wire.description)
      await field(root, 'Rationale').fill(wire.rationale)
      await field(root, 'Chosen option').fill('')
      await submit(save, 'PATCH', path, wire, 204)
      await done(root)
    })
    // Obrain stores an empty string but exposes an absent choice as JSON null.
    Object.assign(decision, wire, { chosen_option: null })
    record(24, client, before, compare(await read(path), decision), null)
  }

  async function writeNote(client, project, previous, replacing) {
    const number = replacing ? 42 : previous ? 41 : 40
    const base = previous ? '/notes/' + previous.id : '/notes'
    const path = '/api' + base + (replacing ? '/supersede' : '')
    const before = previous
      ? compare(await read('/api' + base), previous)
      : (await read('/api/notes?workspace_slug=forms-proof')).items.map(n => n.id)
    const content = (replacing ? 'Replacement ' : previous ? 'Revised ' : 'Original ') + project.slug
    const tags = replacing ? ['next'] : previous ? [] : ['first', 'global']
    const importance = previous ? 'medium' : 'high'
    const values = { content, tags, importance }
    const wire = number === 41 ? values : { ...values, project_id: project.id, note_type: 'tip' }
    return screen(client, base, async (page, submit) => {
      if (!previous) await button(page, 'New note').first().click()
      else await openMenu(page, previous.content, replacing ? 'Supersede with new version' : 'Edit')
      const title = replacing ? 'Supersede with a new version' : previous ? 'Edit note' : 'Create note'
      const { root, save } = dialog(page, title)
      const area = root.locator('textarea')
      if (!previous) {
        await save.click()
        await root.getByText('Content is required', { exact: true }).waitFor()
        await choose(page, root, client, 'Project', project.id, project.name)
        await choose(page, root, client, 'Type', 'tip', 'Tip')
      } else {
        await prefilled(area, previous.content)
        await prefilled(field(root, 'Tags'), previous.tags.join(', '))
      }
      if (!replacing) await choose(page, root, client, 'Importance', importance, previous ? 'Medium' : 'High')
      await area.fill(content)
      await field(root, 'Tags').fill(tags.join(', '))
      const response = await submit(save, number === 41 ? 'PATCH' : 'POST', path, wire, number === 41 ? 200 : 201)
      await done(root)
      const expected = number === 41 ? { ...previous, ...values } : wire
      const note = identified(response, expected)
      if (number === 41) assert.equal(note.id, previous.id)
      else if (number === 40) assert(!before.includes(note.id))
      else {
        assert.notEqual(note.id, previous.id)
        assert.equal(response.supersedes, previous.id)
        note.supersedes = previous.id
        previous.superseded_by = note.id
        compare(await read('/api' + base), previous)
      }
      const immediate = compare(await read('/api/notes/' + note.id), note)
      record(number, client, before, immediate, note)
      return note
    }, replacing)
  }


  const documentContent = name => Buffer.from('Temporary native Obrain document ' + name + '\n')
  async function fixtureDocument(project) {
    // The historical operation is DELETE. POST only creates the test fixture.
    const filename = project.slug + '-temporary.txt'
    const buffer = documentContent(filename)
    const result = await api.post('/api/documents', {
      multipart: { file: { name: filename, mimeType: 'text/plain', buffer }, project_id: project.id },
      maxRedirects: 0,
    })
    assert.equal(result.status(), 201)
    return identified(await result.json(), { filename, size_bytes: buffer.length, project_id: project.id })
  }
  async function documentState(doc, deleted) {
    const path = '/api/documents/' + doc.id
    const list = await read('/api/documents?project_id=' + doc.project_id)
    assert.equal(list.items.some(row => row.id === doc.id), !deleted)
    const metadata = await api.get(path, { maxRedirects: 0 })
    const raw = await api.get(path + '/raw', { maxRedirects: 0 })
    assert.equal(metadata.status(), deleted ? 404 : 200)
    assert.equal(raw.status(), deleted ? 404 : 200)
    if (!deleted) {
      compare(await metadata.json(), doc)
      assert.deepEqual(await raw.body(), documentContent(doc.filename))
    }
    return { id: doc.id, listed: !deleted, metadata: metadata.status(), raw: raw.status() }
  }
  async function removeDocument(client, doc) {
    const before = await documentState(doc, false)
    await screen(client, '/documents', async (page, submit) => {
      const title = 'Delete document?'
      await openMenu(page, doc.filename, 'Delete')
      const { root } = dialog(page, title)
      await button(root, 'Cancel').click()
      await done(root)
      assert.deepEqual(await documentState(doc, false), before)
      await openMenu(page, doc.filename, 'Delete')
      await submit(button(root, 'Delete'), 'DELETE', '/api/documents/' + doc.id, null, 204)
      await done(root)
      await page.getByText(doc.filename, { exact: true }).waitFor({ state: 'hidden' })
    })
    record(26, client, before, await documentState(doc, true), null)
  }

  // #34 exercises only synthetic tasks on a disposable process, with no
  // provider, real user, runner, external repository or external delivery.
  // reports.rs exposes the process-local tracker. No Obrain durability credit.
  async function tracker(target) {
    const query = '?target_type=task&target_id=' + target
    const entries = await read('/api/feedback' + query)
    const stats = await read('/api/feedback/stats' + query)
    assert.equal(stats.total_feedback_count, entries.length)
    return entries
  }
  async function syntheticFeedback(client, linked, project) {
    // Deliberately different from the plan default. An implementation which
    // blindly passes plan.project_id would attach the signal to the wrong repo.
    assert.notEqual(linked.project_id, project.id)
    const title = 'Synthetic isolated case ' + client
    const { id } = await call('POST', '/api/plans/' + linked.id + '/tasks',
      { title, description: 'Disposable feedback contract fixture' })
    const task = '/api/tasks/' + id
    await call('PUT', task + '/execution-project', { project_id: project.id }, 204)
    const before = await tracker(id)
    assert.deepEqual(before, [])
    // A human PATCH to completed records its own +1 (modules/tasks.rs).
    // The form must add a separate vote, even when its score is also +1.
    await call('PATCH', task, { status: 'completed' }, 204)
    assert.equal((await read(task)).task.status, 'completed')
    assert.equal((await read(task + '/plan')).project.id, project.id)
    const values = { target_type: 'task', target_id: id, project_id: project.id,
      score: client === 'react' ? 1 : -1 }
    const completed = await tracker(id)
    assert.equal(completed.length, 1)
    const completion = identified(completed[0], { target_type: 'task', target_id: id, project_id: project.id, score: 1 })
    await call('POST', '/api/feedback', { ...values, score: 2 }, 400)
    assert.deepEqual(await tracker(id), completed)
    const route = client === 'react' ? '/plans/' + linked.id + '?view=list' : '/tasks/' + id
    const response = await screen(client, route, async (page, submit) => {
      if (client === 'react') await button(page, 'Show steps of ' + title).click()
      else await page.locator('a.po-parent').filter({ hasText: project.name }).waitFor()
      const wire = client === 'react' ? values : { ...values, comment: null, session_id: null }
      const label = values.score === 1 ? 'Delivered' : 'Not delivered'
      const accepted = await submit(button(page, label), 'POST', '/api/feedback', wire, 201)
      await page.getByText('Verdict recorded', { exact: true }).waitFor()
      return identified(accepted, values)
    })
    const entries = await tracker(id)
    assert.deepEqual(entries.slice(1), completed, 'expected exactly one new verdict, newest first')
    const immediate = compare(entries[0], response)
    assert.notEqual(immediate.id, completion.id)
    report.transient.push({ number: 34, client, before, completion, rejected: 400, immediate,
      plan_default: linked.project_id, operation: 'src/services/feedback.ts:66' })
    return values
  }
  async function trackerReopened(client, feedback) {
    const reopened = await tracker(feedback.target_id)
    assert.deepEqual(reopened, [], 'feedback tracker is specified as process-local')
    const task = '/api/tasks/' + feedback.target_id
    assert.equal((await read(task)).task.status, 'completed')
    assert.equal((await read(task + '/plan')).project.id, feedback.project_id)
    report.transient.push({ number: 34, client, target_id: feedback.target_id, reopened,
      operation: 'src/services/feedback.ts:66' })
  }

  async function verifyRow(row, task, removed = false) {
    const linked = await planState(row.linked, row.members)
    const full = await read('/api/tasks/' + task.id)
    const saved = compare(full.task, task)
    assert.equal(full.steps.length, 1)
    assert.equal(full.decisions.length, 1)
    compare(full.steps[0], row.step)
    compare(full.decisions[0], row.decision)
    const step = compare(await read('/api/steps/' + row.step.id), row.step)
    const decision = compare(await read('/api/decisions/' + row.decision.id), row.decision)
    const links = await read('/api/decisions/' + decision.id + '/affects')
    assert.equal(links.length, 1)
    const link = compare(links[0], row.link)
    const notes = []
    for (const note of row.notes) notes.push(compare(await read('/api/notes/' + note.id), note))
    const document = await documentState(row.document, removed)
    report.additionalReads.push({ linked, task: saved, step, decision, link, notes, document })
    for (const client of clients) {
      // Each client must see the other client's records. Read-only visits must
      // not produce an extra mutation, including after both process restarts.
      const checks = [
        ['/plans/' + linked.id, linked.title],
        ['/tasks/' + task.id + '?view=list', saved.title, step.description, decision.description],
        ['/decisions/' + decision.id, decision.description, link.impact_description],
        ...notes.map(n => ['/notes/' + n.id, n.content]),
      ]
      for (const [path, title, ...details] of checks) {
        await screen(client, path, async page => {
          // A stale title such as “Update this edited” also contains “Update this”.
          // Capture visible text, scoped to the page header for both clients.
          const heading = page.locator('header').getByRole('heading', { level: 1, ...exact(title) })
          await heading.waitFor()
          const current = new URL(page.url())
          const base = (client === 'leptos' ? '/next' : '') + scope
          assert(current.pathname.startsWith(base + '/'))
          const observed = { client, path: current.pathname.slice(base.length),
            title: (await heading.innerText()).trim(), details: [] }
          for (const text of details) {
            const detail = page.getByText(text, { exact: true }).first()
            await detail.waitFor()
            observed.details.push((await detail.innerText()).trim())
          }
          assert.deepEqual(observed, { client, path: path.split('?')[0], title, details })
          report.dom.push(observed)
        })
      }
    }
  }

  report.additionalReads = []
  report.transient = []
  if (phase === 'write') {
    for (const [i, client] of clients.entries()) {
      const project = projects[i]
      const task = plan.tasks[i]
      const linked = await createPlan(client, project)
      const step = await taskChild(client, task, 'steps')
      const decision = await taskChild(client, task, 'decisions')
      const link = await affectsFile(client, project, decision)
      const note = await writeNote(client, project)
      const document = await fixtureDocument(project)
      rows.push({ linked, members: [project.id], step, decision, link, notes: [note], document })
    }
  }
  assert.equal(rows.length, 2)
  for (const [i, row] of rows.entries()) await verifyRow(row, plan.tasks[i], updated)
  if (editing) {
    for (const [i, row] of rows.entries()) {
      const client = clients[1 - i]
      const task = plan.tasks[i]
      row.linked = await editPlan(client, row.linked, row.members, projects[i + 2])
      row.linked = await editPlan(client, row.linked, row.members, null)
      await editTask(client, task)
      await editStep(client, task, row.step)
      await editDecision(client, row.decision)
      row.notes[0] = await writeNote(client, projects[i], row.notes[0], false)
      row.notes.push(await writeNote(clients[i], projects[i], row.notes[0], true))
      await removeDocument(client, row.document)
      row.feedback = await syntheticFeedback(client, row.linked, projects[i])
      await verifyRow(row, task, true)
    }
    writeFileSync(join(directory, 'expanded-edited.json'), JSON.stringify(rows), { flag: 'wx' })
    writeFileSync(join(directory, 'edited-plan.json'), JSON.stringify(plan), { flag: 'wx' })
  } else if (!updated) writeFileSync(ledger, JSON.stringify(rows), { flag: 'wx' })
  if (updated) {
    for (const [i, row] of rows.entries()) await trackerReopened(clients[1 - i], row.feedback)
  }
  const required = editing ? [24, 26, 41, 42, 53, 53, 83, 85] : updated ? [] : [25, 40, 52, 84, 86]
  for (const client of clients) {
    assert.deepEqual(evidence.filter(e => e.client === client).map(e => e.number).sort(), required)
  }
  assert.equal(report.writes.length, { write: 20, 'read-and-clear': 24, 'read-deleted': 0 }[phase])
}
