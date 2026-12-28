// Evaluated in the installed app's main WKWebView. Credentials belong to this
// ephemeral fixture. No HTTP interception, state injection or replacement IPC.
function showsAnchorKind(words, labels, kind) {
  // texts::open writes the full HTML tag (e.g. pt-BR or zh-Hans).
  const code = document.documentElement.lang.split('-')[0]
  const expected = labels[code]?.[kind]
  const facts = words.closest('li.po-row').querySelectorAll('.po-row-facts > .po-fact')
  return Boolean(expected && facts.length === 1 && facts[0].getClientRects().length &&
    facts[0].innerText.trim() === expected)
}

(async fixture => {
  let stage = 'origin'
  const check = condition => { if (!condition) throw new Error(stage) }
  const until = async predicate => {
    const end = Date.now() + 60000
    do {
      const current = predicate()
      if (current) return current
      await new Promise(resolve => setTimeout(resolve, 100))
    } while (Date.now() < end)
    throw new Error(stage)
  }
  const find = selector => until(() =>
    [...document.querySelectorAll(selector)].find(el => !el.disabled && el.getClientRects().length))
  const link = path => 'a[href="' + path + '"]'
  const click = async selector => (await find(selector)).click()
  const fill = async (selector, value) => {
    const field = await find(selector)
    field.value = value
    field.dispatchEvent(new Event('input', { bubbles: true }))
    field.dispatchEvent(new Event('change', { bubbles: true }))
  }
  const preferences = saved => {
    const entries = Object.entries(fixture.preferences)
    check(Object.keys(saved).length === entries.length && entries.every(([k, v]) => saved[k] === v))
  }

  try {
    check(location.protocol === 'tauri:' && location.host === 'localhost')
    stage = 'login'
    await fill('input[type=email]', fixture.credentials.email)
    await fill('input[type=password]', fixture.credentials.password)
    await click('form button[type=submit]')
    const workspace = '/next/workspace/upgrade'
    const original = link(workspace + '/overview')
    const created = link('/next/workspace/native-desktop/overview')
    stage = 'migrated workspace'
    check((await find(original)).innerText.trim() === 'Upgrade')

    stage = 'preferences'
    await click(link('/next/settings'))
    const selector = '[data-desktop-preferences="readonly"]'
    await find(selector + ' [data-preference="port"]')
    const box = document.querySelector(selector)
    check(!box.querySelector('input, button, select, textarea, [contenteditable]'))
    check(!box.innerText.includes('/test-profile/private-path'))
    preferences(Object.fromEntries([...box.querySelectorAll('[data-preference]')].map(el => {
      check(el.getClientRects().length && el.innerText.trim())
      return [el.dataset.preference, JSON.parse(el.dataset.value ?? el.innerText.trim())]
    })))
    await click('.po-page-head ' + link('/next/'))
    await find(original)

    stage = 'workspace ' + fixture.phase
    if (fixture.phase === 'write') {
      check(!document.querySelector(created))
      await click('.po-page-head button')
      await fill('dialog[open] input', 'Native desktop')
      await click('dialog[open] button[type=submit]')
    } else {
      check(fixture.phase === 'reopen')
    }
    check((await find(created)).innerText.trim() === 'Native desktop')
    check(document.querySelectorAll(created).length === 1)
    await click(original)
    stage = 'native connection and project'
    await find('.po-shell .po-line--open')
    check((await find(link(workspace + '/projects/fixture'))).innerText.trim() === 'Fixture')
    const status = await window.__TAURI__.core.invoke('po_transport')
    check(status.transport === 'ipc' && status.engine === 'ready')
    check(status.http.enabled === false && status.http.listening === false)
    preferences(status.preferences)

    stage = 'migrated notes'
    const path = workspace + '/notes'
    const notes = await until(() => document.querySelector(link(path)))
    if (!notes.getClientRects().length) notes.closest('ul').parentElement.querySelector('button').click()
    await click(link(path))
    const rows = () => [...document.querySelectorAll('.po-rows > li .po-row-link[href^="' + path + '/"]')]
    await until(() => rows().length >= fixture.notes.length)
    check(location.href === 'tauri://localhost' + path)
    check(rows().length === fixture.notes.length && rows().every((row, i) => {
      const note = fixture.notes[i]
      const preview = row.closest('li').querySelector('.po-row-says')
      const rendered = preview ? preview.innerText.trim() : ''
      return row.getAttribute('href') === path + '/' + note.id &&
        row.innerText.trim() === note.title && row.getClientRects().length &&
        rendered === note.preview && (!preview || preview.getClientRects().length)
    }))

    // Follow rendered links, without fetching a parallel copy of the graph.
    const { project, plan, task, decision, notes: samples } = fixture.links
    const planPath = workspace + '/plans/' + plan
    const taskPath = workspace + '/tasks/' + task
    const decisionPath = workspace + '/decisions/' + decision
    const detail = async (target, title) => {
      await until(() => location.pathname === target &&
        [...document.querySelectorAll('article.po-page h1')].some(el =>
          el.getClientRects().length && el.innerText.trim() === title))
    }
    const rowLink = target => 'article.po-page a.po-row-link[href="' + target + '"]'
    for (const [i, id] of samples.entries()) {
      stage = i === 0 ? 'historical note links' : 'Obrain note links'
      const target = path + '/' + id
      await click('a.po-row-link[href="' + target + '"]')
      await detail(target, fixture.notes.find(n => n.id === id).title)
      const toPlan = await find(rowLink(planPath))
      const toTask = await find(rowLink(taskPath))
      const group = toPlan.closest('ul.po-rows')
      check(group && group === toTask.closest('ul.po-rows'))
      check(!group.querySelector('.po-status.po-tone--danger'))
      check(toPlan.innerText.trim() === plan && toTask.innerText.trim() === task)
      const ids = [...group.querySelectorAll('.po-row-words')].map(el => {
        check(el.getClientRects().length)
        const id = el.innerText.trim()
        const kind = id === project ? 'project' : id === plan ? 'plan' : id === task ? 'task' : null
        check(kind && showsAnchorKind(el, fixture.anchorLabels, kind))
        // A project UUID has no slug to navigate to, unlike a plan or task.
        if (id === project) check(!el.querySelector('a'))
        return id
      })
      const expected = [project, plan, task].sort()
      check(ids.length === expected.length && ids.sort().every((value, j) => value === expected[j]))
      if (i === 0) await click('article.po-page a.po-parent[href="' + path + '"]')
      else toPlan.click()
    }
    stage = 'plan and task'
    await detail(planPath, 'Passage')
    check((await find('article.po-page .po-said')).innerText.trim() === 'Données antérieures')
    const toTask = await find(rowLink(taskPath))
    check(toTask.innerText.trim() === 'Vérifier')
    toTask.click()
    await detail(taskPath, 'Vérifier')
    check((await find('article.po-page .po-said')).innerText.trim() === 'Vérifier la reprise')
    stage = 'step and decision'
    const toDecision = await find(rowLink(decisionPath))
    check(toDecision.innerText.trim() === 'Conserver les UUID')
    const numbers = document.querySelectorAll('article.po-page li.po-row .po-number')
    check(numbers.length === 1 && numbers[0].innerText.trim() === '1')
    const step = numbers[0].closest('li.po-row').querySelector('.po-row-words')
    check(step && step.getClientRects().length && step.innerText.trim() === 'Relire')
    toDecision.click()
    await detail(decisionPath, 'Conserver les UUID')
    const rationale = await find('article.po-page .po-section > .po-card > .po-prose')
    check(rationale.innerText.trim() === 'Références durables')
    const alternatives = rationale.closest('.po-section').nextElementSibling
    const options = alternatives.querySelectorAll('ul.po-rows > li .po-row-words')
    check(options.length === 1 && options[0].getClientRects().length &&
      options[0].innerText.trim() === 'Recréer les liens')
    window.__PO_MAC_PROBE__ = 'passed'
  } catch {
    window.__PO_MAC_PROBE__ = 'failed ' + stage
  }
})
