"""Synthetic negative tests for the verifier. These are not browser evidence."""
from copy import deepcopy
import unittest
from uuid import uuid4

from verify_spaces import expected_phase, KINDS, OWNERS, PHASES, verify_spaces


def fixture():
    runs = []
    for mode in ("term", "kill"):
        projects = [str(uuid4()) for _ in range(4)]
        plan = dict(projects=[dict(id=uid) for uid in projects])
        ids = {"primary": str(uuid4())}
        for owner in OWNERS:
            ids[owner] = {key: str(uuid4()) for key in ("id", *KINDS)}
        phases = [dict(phase=p, plan=plan, spaces=deepcopy(expected_phase(p, ids, projects)))
                  for p in PHASES]
        runs.append(dict(mode=mode, phases=phases))
    return dict(runs=runs)


class WorkspaceEvidence(unittest.TestCase):
    def setUp(self):
        self.proof = fixture()
        self.start, self.middle, self.after = [
            p["spaces"] for p in self.proof["runs"][1]["phases"]
        ]

    def rejected(self):
        with self.assertRaises(ValueError):
            verify_spaces(self.proof)

    def test_missing_derived_component(self):
        self.middle["guards"][0]["components"].pop()
        self.rejected()

    def test_distinguish_manual_from_derived_components(self):
        self.after["guards"][0]["components"][0]["config"] = None
        self.rejected()

    def test_wrong_owner_after_restart(self):
        self.middle["guards"][1]["components"][1]["workspace_id"] = self.start["ids"]["react"]["id"]
        self.rejected()

    def test_unexpected_component_before_restart(self):
        self.start["guards"][1]["components"].append(self.middle["guards"][0]["components"][0])
        self.rejected()

    def test_complete(self):
        self.assertEqual(verify_spaces(self.proof), [90, 91, 94, 95])
        self.assertEqual([len(entry["writes"]) for entry in
                          (self.start, self.middle, self.after)], [6, 2, 0])

    def test_drop_each_record(self):
        for phase in (self.start, self.middle, self.after):
            for category in ("dom", "reads", "writes", "guards", "invalid"):
                records = phase[category]
                for i in range(len(records)):
                    with self.subTest(category=category, index=i):
                        record = records.pop(i)
                        self.rejected()
                        records.insert(i, record)

    def test_wrong_editor(self):
        self.middle["writes"][0]["client"] = "leptos"
        self.rejected()

    def test_incomplete_cross_read(self):
        self.after["dom"][0]["description"] = ""
        self.rejected()

    def test_invalid_slug_sent(self):
        self.middle["writes"][0]["body"]["slug"] = "x"
        self.rejected()

    def test_scope_leak(self):
        self.after["reads"][0]["resources"]["detail"]["workspace_id"] = self.start["ids"]["primary"]
        self.rejected()

    def test_without_detail(self):
        self.middle["reads"][1]["components"]["detail"]["tags"] = []
        self.rejected()

    def test_wrong_collection(self):
        self.middle["reads"][1]["resources"]["listed"] = []
        self.rejected()

    def test_primary_modified(self):
        self.after["guards"][0]["projects"].pop()
        self.rejected()

    def test_reused_primary(self):
        self.start["ids"]["primary"] = self.proof["runs"][0]["phases"][0]["spaces"]["ids"]["primary"]
        self.rejected()

    def test_duplicate_identity(self):
        self.start["ids"]["react"]["id"] = self.start["ids"]["leptos"]["id"]
        self.rejected()

    def test_rewrite_on_final_read(self):
        self.after["writes"] = self.middle["writes"]
        self.rejected()

    def test_missing_extension(self):
        del self.proof["runs"][0]["phases"][0]["spaces"]
        self.rejected()


if __name__ == "__main__":
    unittest.main()
