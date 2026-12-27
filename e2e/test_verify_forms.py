"""Rejection checks only. These tests never manufacture a successful browser run."""
import unittest
from verify_forms import (REACT_SHA, PO_SHA, revisions, verify, expected_tasks,
                          verify_extra_dom, verify_later_rejections)


class CrossReads(unittest.TestCase):
    """One synthetic API snapshot. This is not a browser report."""
    def setUp(self):
        state = dict(linked=dict(id="p", title="Plan"), task=dict(id="t", title="Task"),
                     step=dict(description="Step"), decision=dict(id="d", description="Decision"),
                     link=dict(impact_description="Impact"),
                     notes=[dict(id="n", content="Original"), dict(id="m", content="Next")])
        self.views = [dict(client="react", constraint="c", enforced_by="CI")]
        for client in ("react", "leptos"):
            for path, title, details in [
                ("/plans/p", "Plan", []),
                ("/tasks/t", "Task", ["Step", "Decision"]),
                ("/decisions/d", "Decision", ["Impact"]),
                ("/notes/n", "Original", []),
                ("/notes/m", "Next", []),
            ]:
                self.views.append(dict(client=client, path=path, title=title, details=details))
        self.phase = dict(dom=self.views, additionalReads=[state])

    def test_exact_pages_on_both_clients(self):
        verify_extra_dom(self.phase)

    def test_missing_and_repeated_pages(self):
        for i in range(1, len(self.views)):
            with self.subTest(i=i), self.assertRaises(ValueError):
                verify_extra_dom(dict(self.phase, dom=self.views[:i] + self.views[i + 1:]))
        with self.assertRaises(ValueError):
            verify_extra_dom(dict(self.phase, dom=self.views + self.views[1:]))

    def test_wrong_client_stale_title_wrong_id_and_broken_relationship(self):
        for i, change in [(6, dict(client="react")), (7, dict(title="Task edited")),
                          (10, dict(path="/notes/n")), (2, dict(details=["Step"])),
                          (3, dict(details=["Wrong impact"]))]:
            views = self.views.copy()
            views[i] = dict(views[i], **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_extra_dom(dict(self.phase, dom=views))


class ReportChecks(unittest.TestCase):
    def setUp(self):
        self.pair = dict(react_sha="ee93ee0b7d8ca6f81d22524ef2f1634a8782695b",
                         po_sha="e8e96b1681d2e560bf808feb7b090192440b7539")

    def test_missing_or_unexpected_refusals(self):
        feedback = dict(method="POST", path="/api/feedback", status=400)
        for early, late, core in [
            ([], [], False),
            ([feedback], [], False),
            ([feedback, dict(feedback, status=404)], [], False),
            ([feedback, dict(feedback, path="/api/tasks")], [], False),
            ([feedback, feedback], [feedback], False),
            ([feedback], [], True),
        ]:
            with self.subTest(early=early, late=late, core=core), self.assertRaises(ValueError):
                verify_later_rejections(dict(rejected=early), dict(rejected=late), core)

    def test_only_extended_edits_persist(self):
        initial = [dict(id=i, title=str(i), tags=["keep"]) for i in range(4)]
        for position in range(3):
            self.assertEqual(expected_tasks(initial, position, True), initial)
        self.assertEqual(expected_tasks(initial, 0, False), initial)
        changed = expected_tasks(initial, 1, False)
        self.assertEqual(changed, expected_tasks(initial, 2, False))
        self.assertEqual(changed[2:], initial[2:])
        self.assertEqual(changed[0]["tags"], [])
        self.assertEqual(changed[1]["title"], "1 edited")
        self.assertEqual(initial[0]["tags"], ["keep"])

    def test_pinned_commits(self):
        revisions(self.pair)
        revisions(dict(react_sha=PO_SHA, po_sha=REACT_SHA), PO_SHA, REACT_SHA)

    def test_wrong_commit_rejected(self):
        for key in self.pair:
            with self.subTest(key=key), self.assertRaises(ValueError):
                revisions({**self.pair, key: "a" * 40})

    def test_missing_commit_rejected(self):
        with self.assertRaises(ValueError):
            revisions(dict(react_sha=REACT_SHA))

    def test_wrong_backend_rejected(self):
        with self.assertRaises(ValueError):
            verify(dict(backend="neo4j", skipped=[], **self.pair))

    def test_skipped_rejected(self):
        with self.assertRaises(ValueError):
            verify(dict(backend="obrain", skipped=[54], **self.pair))

    def test_incomplete_runs_rejected(self):
        for modes in ([], ["term"], ["term", "term"], ["kill"]):
            data = dict(backend="obrain", skipped=[], **self.pair,
                        runs=[dict(mode=mode) for mode in modes])
            with self.subTest(modes=modes), self.assertRaises(ValueError):
                verify(data)

    def test_recreated_base_rejected(self):
        runs = [dict(mode=mode, servers=[dict(create=True)] * 3) for mode in ("term", "kill")]
        with self.assertRaises(ValueError):
            verify(dict(backend="obrain", skipped=[], runs=runs, **self.pair))


if __name__ == "__main__":
    unittest.main()
