"""Synthetic gate tests only. Never use these data as evidence of a CI result."""

import os
from pathlib import Path
import tempfile
import unittest

import write_scenarios as gate

ROOT = Path(os.environ.get("WRITE_SCENARIO_ROOT", gate.HERE.parent))
SHA = "a" * 40


class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.required = gate.audit(ROOT)

    def setUp(self):
        self.data = {"head_sha": SHA, "id": 123, "jobs": []}
        for number, name in enumerate(("round-trip", "persistence"), 1):
            names = sorted({s for group in self.required.values() for j, s in group if j == name})
            steps = [dict(name=s, number=i, status="completed", conclusion="success")
                     for i, s in enumerate(names, 50)]
            self.data["jobs"].append(dict(id=number, run_id=123, name=name, status="completed",
                                          conclusion="success", steps=steps))
        self.browser, self.persistence = self.data["jobs"]

    def result(self):
        return gate.evaluate(self.required, self.data, SHA)

    def test_exact_assignment(self):
        self.assertEqual(len(self.browser["steps"]), 30)
        self.assertEqual(len(self.persistence["steps"]), 4)
        self.assertEqual(self.result()["passed"], 95)
        self.assertTrue(self.result()["complete"])
        for job in self.data["jobs"]:
            job["head_sha"] = SHA
        self.assertTrue(gate.evaluate(self.required, self.data["jobs"], SHA)["complete"])

    def test_mapping_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "changed.tsv"
            original = (gate.HERE / "write_scenarios.tsv").read_text()
            copy.write_text(original.replace("startRun", "somethingElse"))
            with self.assertRaises(ValueError):
                gate.audit(ROOT, copy)

    def test_no_sha_inference(self):
        with self.assertRaises(ValueError):
            gate.evaluate(self.required, self.data["jobs"], SHA)
        self.data["head_sha"] = "b" * 40
        with self.assertRaises(ValueError):
            self.result()

    def test_mixed_results(self):
        for field, value in (("run_id", 124), ("head_sha", "b" * 40), ("id", 1),
                             ("name", "round-trip"), ("run_attempt", 2)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                gate.evaluate(self.required, {**self.data, "jobs": [
                    self.browser, {**self.persistence, field: value}]}, SHA)

    def test_every_required_step_matters(self):
        for job in self.data["jobs"]:
            for step in job["steps"]:
                with self.subTest(step=step["name"]):
                    step["conclusion"] = "skipped"
                    ids = [i for i, group in self.required.items() if (job["name"], step["name"]) in group]
                    self.assertEqual(self.result()["unproven"], ids)
                    step["conclusion"] = "success"

    def test_no_job_inference(self):
        self.persistence["steps"] = []
        self.assertEqual(self.result()["unproven"], ["W076", "W089"])
        self.assertFalse(self.result()["complete"])
        self.browser["steps"] = None
        self.assertEqual(self.result()["passed"], 0)

    def test_duplicate(self):
        self.browser["steps"].append(self.browser["steps"][0])
        with self.assertRaises(ValueError):
            self.result()

    def test_w063_requires_completed_step(self):
        target = next(step for step in self.browser["steps"] if "W063" in step["name"])
        for state, conclusion in (("queued", "success"), ("completed", "failure"), ("completed", None)):
            target.update(status=state, conclusion=conclusion)
            self.assertEqual(self.result()["unproven"], ["W063"])

    def test_failed_job_blocks_completion(self):
        self.persistence["conclusion"] = "failure"
        self.assertFalse(self.result()["complete"])


if __name__ == "__main__":
    unittest.main()
