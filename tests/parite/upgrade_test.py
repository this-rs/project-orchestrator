"""Negative controls for the upgrade oracle. The browser and migration gates run separately."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import parse_qs, urlparse

from upgrade import check_account, expected_account, indexed_notes
from upgrade import add, loss_rounds, verify_recovery, check_anchors, check_pages, marker, partial_copy, stop_during_copy, v20_command


class AccountContinuity(unittest.TestCase):
    def test_same_permissions_and_identity(self):
        email = "fixture@example.test"
        account = expected_account(email)
        check_account(dict(account, picture_url=None), email)
        for change in ({"id": expected_account("second@example.test")["id"]},
                       {"email": "second@example.test"}, {"is_root": False}, {"is_root": 1}):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                check_account({**account, **change}, email)


class RawIndex(unittest.TestCase):
    def setUp(self):
        self.one = dict(id="a", project_id="p", content="changed", tags=["tag"], status="active", note_type="tip")
        self.two = dict(self.one, id="b", status="needs_review")
        self.state = {"notes": {"a": self.one, "b": self.two}, "deleted": ["c"]}

    def check(self, *rows, total=2):
        return indexed_notes({"results": rows, "total": total}, self.state)

    def test_digest_ignores_response_order_and_unused_fields(self):
        self.assertEqual(self.check(self.one, self.two), self.check(dict(self.two, score=1), self.one))

    def test_rejects_stale_text_and_status_hidden_by_a_graph_join(self):
        for stale in (dict(self.two, content="previous"), dict(self.two, status="active")):
            with self.assertRaisesRegex(AssertionError, "fields differ"):
                self.check(self.one, stale)

    def test_rejects_duplicate_and_deleted_documents_at_equal_count(self):
        with self.assertRaisesRegex(AssertionError, "duplicate"):
            self.check(self.one, self.one)
        with self.assertRaisesRegex(AssertionError, "deleted"):
            self.check(self.one, dict(self.two, id="c"))

    def test_rejects_a_truncated_response(self):
        with self.assertRaisesRegex(AssertionError, "size"):
            self.check(self.one, self.two, total=3)


class InitialLinks(unittest.TestCase):
    def test_seed_and_change_keep_exactly_the_submitted_links(self):
        # The old sweep can create the project edge before POST merges it.
        # Keep a separate copy of the server side so a second project in
        # the expected ledger cannot pass by aliasing the list sent to POST.
        from uuid import uuid4
        from upgrade import NOTES, seed, change

        stored = {}

        def request(path, method="GET", body=None):
            if method == "POST":
                uid = str(uuid4())
                if path == NOTES:
                    stored[uid] = [dict(a) for a in body["anchors"]]
                return {"id": uid}
            if path.startswith("/api/tasks/") and method == "GET":
                return {"steps": [{"id": str(uuid4())}]}
            self.assertTrue(path.startswith(NOTES + "/"))
            uid = path.rsplit("/", 1)[1]
            if method == "DELETE":
                del stored[uid]
            elif method == "GET":
                return {"id": uid, "anchors": stored[uid]}
            else:
                self.assertEqual(method, "PATCH")
                self.assertIn(uid, stored)

        state = seed(request, Path("fixture"), "v0.0.21")
        for stage in ("historical", "obrain"):
            if stage == "obrain":
                change(request, state)
            with self.subTest(stage=stage):
                self.assertEqual(len(stored), 27)
                self.assertEqual(stored.keys(), state["anchors"].keys())
                for uid, links in stored.items():
                    check_anchors(dict(id=uid, anchors=links), state["anchors"][uid])
                for uid in state["search"].values():
                    expected = [dict(entity_type=k, entity_id=state[k]) for k in ("project", "task", "plan")]
                    check_anchors(dict(id=uid, anchors=state["anchors"][uid]), expected)

    def test_project_link_is_deterministic_with_or_without_the_legacy_sweep(self):
        for number, kinds in [(0, ["project", "plan"]), (1, ["project", "task"]),
                              (27, ["project", "task", "plan"]), (29, ["project", "task", "plan"])]:
            for sweep in (False, True):
                with self.subTest(number=number, sweep=sweep):
                    state = dict(project="p", plan="a", task="b", notes={}, anchors={})
                    project = dict(entity_type="project", entity_id="p")
                    actual = [project] if sweep else []

                    def write(path, method, data):
                        self.assertEqual((method, path), ("POST", "/api/notes"))
                        self.assertEqual([a["entity_type"] for a in data["anchors"]], kinds)
                        for anchor in data["anchors"]:
                            if anchor not in actual:
                                actual.append(anchor)
                        return {"id": "00000000-0000-4000-8000-000000000001"}

                    note_id = add(write, state, number, "fixture")
                    wanted = [dict(entity_type=k, entity_id=state[k]) for k in kinds]
                    self.assertEqual(state["anchors"][note_id], wanted)
                    check_anchors(dict(id=note_id, anchors=actual), wanted)
                    for wrong in (actual[1:], actual + [project],
                                  [dict(project, entity_id="elsewhere")] + actual[1:]):
                        with self.assertRaises(AssertionError):
                            check_anchors(dict(id=note_id, anchors=wrong), wanted)


class Interruption(unittest.TestCase):
    def test_kill_the_child_only_after_it_has_written_to_the_staging_area(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = ("from pathlib import Path; import time; "
                      "p=Path('.obrain.po-copy'); p.mkdir(); (p/'data').write_text('partial'); time.sleep(10)")
            with subprocess.Popen([sys.executable, "-c", script], cwd=root) as process:
                stop_during_copy(process, root)
            self.assertEqual((partial_copy(root) / "data").read_text(), "partial")

    def test_a_completed_copy_is_never_counted_as_an_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "obrain").mkdir()
            (root / "obrain" / ".po-migration-done").touch()
            with subprocess.Popen([sys.executable, "-c", "pass"]) as process:
                with self.assertRaisesRegex(AssertionError, "did not observe"):
                    stop_during_copy(process, root)
                self.assertEqual(process.wait(), 0)


class Anchors(unittest.TestCase):
    def test_compare_target_type_id_and_multiplicity_independent_of_order(self):
        task = dict(entity_type="task", entity_id="a")
        plan = dict(entity_type="plan", entity_id="b")
        wanted = [task, plan]
        check_anchors(dict(id="n", anchors=[plan, dict(task, last_verified="later")]), wanted)
        for wrong in ([], [task], [task, task], [plan, task, task],
                      [task, dict(plan, entity_id="c")], [plan, dict(task, entity_type="plan")]):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(AssertionError, "wrong anchors"):
                check_anchors(dict(id="n", anchors=wrong), wanted)


class PreviousRelease(unittest.TestCase):
    def test_v20_cannot_bind_on_the_host_or_use_a_host_database(self):
        root, binary = Path("/tmp/fixture"), Path("/tmp/release/orchestrator")
        with self.assertRaisesRegex(AssertionError, "private network"):
            v20_command(root, binary, 15000, None)
        cmd = v20_command(root, binary, 15000, "fixture-net")
        self.assertEqual(cmd[cmd.index("--network") + 1], "fixture-net")
        self.assertEqual(cmd[cmd.index("--publish") + 1], "127.0.0.1:15000:8080")
        self.assertIn("NEO4J_URI=bolt://graph:7687", cmd)
        self.assertIn("MEILISEARCH_URL=http://search:7700", cmd)
        self.assertEqual(cmd[cmd.index("--entrypoint") + 1], str(binary))


class Pages(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=str(n), project_id="fixture", content=str(n), status="active",
                          tags=["upgrade"], note_type="tip" if n % 2 else "gotcha") for n in range(17)]
        self.expected = {row["id"]: dict(row) for row in self.rows}
        self.revisions = ["first"] * 3

    def read(self, url):
        query = parse_qs(urlparse(url).query)
        start = int(query["offset"][0])
        limit = int(query["limit"][0])
        rows = [n for n in self.rows if n["note_type"] in query.get("note_type", ["tip", "gotcha"])]
        return dict(total=len(rows), items=rows[start:start + limit], revision=self.revisions[start // limit])

    def test_all_pages_and_filtered_pages(self):
        for kind in ("", "tip"):
            check_pages(self.read, self.expected, kind, True)

    def test_equal_totals_and_duplicate_across_pages(self):
        self.rows[7] = self.rows[6]
        with self.assertRaisesRegex(AssertionError, "duplicated"):
            check_pages(self.read, self.expected, "", True)

    def test_content_changed_at_constant_total(self):
        self.rows[11]["content"] = "stale"
        with self.assertRaisesRegex(AssertionError, "changed"):
            check_pages(self.read, self.expected, "", False)

    def test_revision_changed_in_last_page(self):
        self.revisions[-1] = "later"
        with self.assertRaisesRegex(AssertionError, "mixed snapshots"):
            check_pages(self.read, self.expected, "", True)

    def test_missing_filtered_member(self):
        self.rows[7]["note_type"] = "gotcha"
        with self.assertRaisesRegex(AssertionError, "wrong total"):
            check_pages(self.read, self.expected, "tip", True)


class Return(unittest.TestCase):
    def test_empty_graph_and_missing_index_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            data = dict(source="obrain", target="default", verified_at="now",
                        nodes={"Note": 0}, relationships={"HAS": 1},
                        given_to={"neo4j": "returned", "documents": 0})
            file = Path(directory) / ".po-returned"
            file.write_text(json.dumps(data))
            with self.assertRaisesRegex(AssertionError, "empty verification"):
                marker(file.parent, False)
            data["nodes"]["Note"] = 1
            file.write_text(json.dumps(data))
            with self.assertRaisesRegex(AssertionError, "indexed documents"):
                marker(file.parent, False)
            data["given_to"]["documents"] = 10
            file.write_text(json.dumps(data))
            with self.assertRaisesRegex(AssertionError, "notes index"):
                marker(file.parent, False)


class MigratedLoss(unittest.TestCase):
    def setUp(self):
        state = {"search": {"orchiddepot": "a", "orchidretour": "b"},
                 "notes": {"a": {"content": "old"}, "b": {"content": "new"}}}
        self.rounds = loss_rounds(state)
        self.report = {"rounds": [dict(ids=["a", "b"], dropped=2, sequence=str(i),
                                       checkpoint=str(i)) for i in [8, 10, 12]]}

    def test_rounds_need_both_distinct_writes(self):
        verify_recovery(self.report, self.rounds)
        for previous, current in zip(self.rounds, self.rounds[1:]):
            for first, second in zip(previous, current):
                self.assertEqual(second["previous"], first["content"])
                self.assertNotEqual(second["content"], second["previous"])
        self.report["rounds"][1]["ids"] = ["a", "a"]
        with self.assertRaises(AssertionError):
            verify_recovery(self.report, self.rounds)

    def test_reused_checkpoint_is_rejected(self):
        self.report["rounds"][1].update(sequence="8", checkpoint="8")
        with self.assertRaises(AssertionError):
            verify_recovery(self.report, self.rounds)

    def test_missing_round_is_rejected(self):
        self.report["rounds"].pop()
        with self.assertRaises(AssertionError):
            verify_recovery(self.report, self.rounds)


if __name__ == "__main__":
    unittest.main()
