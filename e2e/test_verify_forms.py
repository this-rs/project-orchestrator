"""Rejection checks only. These tests never manufacture a successful browser run."""
import unittest
from verify_forms import REACT_SHA, PO_SHA, revisions, verify


class ReportChecks(unittest.TestCase):
    def setUp(self):
        self.pair = dict(react_sha="ee93ee0b7d8ca6f81d22524ef2f1634a8782695b",
                         po_sha="e8e96b1681d2e560bf808feb7b090192440b7539")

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
