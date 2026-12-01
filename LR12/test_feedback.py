import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import feedback
import search

HERE = Path(__file__).resolve().parent
CORRECTION = {"record_id": "D03", "action": "correct",
              "proposed_description": "Восстановить защитную штору, отделяющую место сварки.",
              "reason": "В источнике указано восстановление шторы."}
ESCALATION = {"record_id": "D05", "action": "escalate",
              "reason": "Проверить, относится ли описание источника к контролю покрытия."}
QUERY = {"query": "защитить сварочный участок занавесом"}
LIGHT = {"query": "недостаточное освещение"}


def body(payload):
    return json.dumps(payload, ensure_ascii=False).encode()


def copy_demo(directory):
    shutil.copyfile(HERE / "config.json", directory / "config.json")
    shutil.copytree(HERE / "data", directory / "data")
    return directory / "config.json"


def stored(directory):
    from contextlib import closing
    path = directory / "runtime/feedback.sqlite3"
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("SELECT * FROM feedback ORDER BY event_id")]


def artefact_hashes(base):
    from hashlib import sha256
    path = base / "data"
    return {item.name: sha256(item.read_bytes()).hexdigest() for item in sorted(path.iterdir())}


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.config = copy_demo(self.directory)

    def call(self, command, payload=None):
        return feedback.handle(command, io.BytesIO(body(payload)), self.config)

    def test_correction_approval_changes_queue_only(self):
        hashes = artefact_hashes(self.directory)
        before = search.handle(io.BytesIO(body(QUERY)), self.config)
        proposed = self.call("submit", CORRECTION)
        self.assertEqual(proposed["status"], "pending_review")
        self.assertEqual(proposed["event"]["role"], "author_demo")
        self.assertEqual(self.call("pending")["events"], stored(self.directory))
        reviewed = self.call("review", {"event_id": proposed["event"]["event_id"],
                                       "decision": "approve", "reason": "Совпадает с источником."})
        self.assertEqual(reviewed["status"], "approved")
        self.assertEqual(reviewed["event"]["reviewer_role"], "reviewer_demo")
        self.assertEqual(self.call("pending")["events"], [])
        self.assertEqual(artefact_hashes(self.directory), hashes)
        self.assertEqual(search.handle(io.BytesIO(body(QUERY)), self.config), before)
        self.assertFalse(reviewed["model_updated"])

    def test_escalation_rejected_with_reason(self):
        event = self.call("submit", ESCALATION)["event"]
        self.assertIsNone(event["proposed_description"])
        response = self.call("review", {"event_id": event["event_id"], "decision": "reject",
                                        "reason": "Источник относится к контролю покрытия."})
        self.assertEqual(response["status"], "rejected")
        self.assertEqual(response["event"]["review_reason"], "Источник относится к контролю покрытия.")

    def test_select_and_reject_are_recorded_and_cannot_be_reviewed(self):
        for action in ("select", "reject"):
            reply = self.call("submit", {"record_id": "D01", "action": action})
            self.assertEqual(reply["status"], "recorded")
            self.assertEqual(self.call("review", {"event_id": reply["event"]["event_id"], "decision": "approve",
                                                  "reason": "Проверка."})["status"], "conflict")
        self.assertEqual(self.call("pending")["events"], [])

    def test_closed_unknown_and_revoked_records(self):
        for record_id in ("D99", "nonexistent"):
            reply = self.call("submit", {"record_id": record_id, "action": "select"})
            self.assertEqual((reply["status"], reply["error"]), ("access_denied", "record_unavailable"))
        self.assertEqual(stored(self.directory), [])
        event = self.call("submit", CORRECTION)["event"]
        path = self.directory / "data/access.json"
        policy = json.loads(path.read_text())
        policy["entries"].pop("D03")
        path.write_bytes(body(policy))
        self.assertEqual(self.call("pending")["events"], [])
        reply = self.call("review", {"event_id": event["event_id"], "decision": "approve", "reason": "Проверка."})
        self.assertEqual(reply["error"], "event_unavailable")
        self.assertEqual(stored(self.directory)[0]["status"], "pending_review")

    def test_requirements_for_fields_and_roles(self):
        requests = (
            ({"record_id": "D03", "action": "correct"}, "invalid_proposed_description"),
            ({"record_id": "D03", "action": "escalate"}, "invalid_reason"),
            ({"record_id": "D03", "action": "select", "role": "reviewer_demo"}, "unexpected_field"),
            ({"record_id": "D03", "action": "correct", "proposed_description": "я"*301}, "invalid_proposed_description"),
        )
        for payload, code in requests:
            self.assertEqual(self.call("submit", payload)["error"], code)
        self.assertEqual(self.call("review", {"event_id": 1, "decision": "approve"})["error"], "invalid_reason")
        self.assertEqual(stored(self.directory), [])

    def test_concurrent_review_resolves_once(self):
        event = self.call("submit", CORRECTION)["event"]
        def decide(decision):
            return self.call("review", {"event_id": event["event_id"], "decision": decision, "reason": "Источник проверен."})
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(decide, ("approve", "reject")))
        final = stored(self.directory)[0]["status"]
        self.assertIn(final, ("approved", "rejected"))
        self.assertCountEqual([reply["status"] for reply in replies], ["conflict", final])

    def test_policy_and_store_unavailable(self):
        policy = self.directory / "data/access.json"
        policy.unlink()
        self.assertEqual(self.call("submit", CORRECTION)["error"], "access_policy_unavailable")
        shutil.copyfile(HERE / "data/access.json", policy)
        (self.directory/"runtime").touch()
        self.assertEqual(self.call("submit", CORRECTION)["error"], "feedback_storage_unavailable")


def capture_examples():
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        cfg = copy_demo(directory)
        traces = []

        def run(script, command, payload, status, exit_code=0):
            args = [sys.executable, str(HERE / script), *command, "--config", str(cfg)]
            result = subprocess.run(args, input=body(payload) if payload is not None else b"",
                                    capture_output=True)
            obj = json.loads(result.stdout)
            assert result.returncode == exit_code and obj["status"] == status and not result.stderr, obj
            traces.append({"command": " ".join(["python",script,*command]), "input": payload,
                           "exit_code": result.returncode, "output": obj})
            return obj

        before = artefact_hashes(directory)
        light = run("search.py", [], LIGHT, "ok")
        welding = run("search.py", [], QUERY, "ok")
        assert welding["results"][0]["document_id"] == "D03"
        assert light["results"][0]["document_id"] == "D05"
        corrected = run("feedback.py", ["submit"], CORRECTION, "pending_review")["event"]
        escalated = run("feedback.py", ["submit"], ESCALATION, "pending_review")["event"]
        submitted = stored(directory)
        queue = run("feedback.py", ["pending"], None, "ok")
        assert submitted == queue["events"]
        run("feedback.py", ["review"], {"event_id": corrected["event_id"], "decision": "approve",
             "reason": "Источник подтверждает, что требуется восстановление защитной шторы."}, "approved")
        run("feedback.py", ["review"], {"event_id": escalated["event_id"], "decision": "reject",
             "reason": "Источник уже описывает освещение при контроле покрытия, карточка соответствует."}, "rejected")
        run("feedback.py", ["submit"], {"record_id": "D99", "action": "select"}, "access_denied", 3)
        search_after = run("search.py", [], QUERY, "ok")
        after = artefact_hashes(directory)
        assert before == after and search_after == welding
        return {"trace": traces, "journal_after_submission": submitted, "journal_after_review": stored(directory),
                "artefacts_before": before, "artefacts_after": after, "search_response_unchanged": True}


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-examples"]:
        result = capture_examples()
        (HERE/"results/feedback_examples.json").write_text(
            json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(f"Captured {len(result['trace'])} CLI interactions.")
    else:
        unittest.main()
