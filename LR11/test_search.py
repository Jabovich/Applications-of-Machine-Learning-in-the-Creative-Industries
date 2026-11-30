"""Test the module and capture complete example responses from fresh CLI processes."""

import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import search

HERE = Path(__file__).resolve().parent
NORMAL = "недостаточное освещение"
SYNONYM = "защитить сварочный участок занавесом"
CLOSED_TERM = "закрытыймакет"


def request(query):
    return json.dumps({"query": query}, ensure_ascii=False)


def demo(directory):
    shutil.copyfile(HERE / "config.json", directory / "config.json")
    shutil.copytree(HERE / "data", directory / "data")
    return directory / "config.json"


def edit(path, update):
    item = json.loads(path.read_text(encoding="utf-8"))
    update(item)
    path.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")


# ID, input, local fixture, expected status, expected code, first hit, fallback flag.
CASES = (
    ("normal", request(NORMAL), "", "ok", None, "D05", False),
    ("synonym", request(SYNONYM), "", "ok", None, "D03", False),
    ("unknown_language", request("minimalist abstract poster"), "", "no_matches", None, None, False),
    ("empty", request("  "), "", "invalid_query", "empty_query", None, False),
    ("max_length", request("а" * 300), "", "no_matches", None, None, False),
    ("long", request("а" * 301), "", "invalid_query", "query_too_long", None, False),
    ("bad_type", request(42), "", "invalid_query", "query_must_be_string", None, False),
    ("not_object", "[]", "", "invalid_query", "object_required", None, False),
    ("bad_json", '{"query":', "", "invalid_query", "invalid_json", None, False),
    ("oversize", " " * 4097, "", "invalid_query", "request_too_large", None, False),
    ("restricted", request(CLOSED_TERM), "", "no_matches", None, None, False),
    ("fallback", request(NORMAL), "missing_lexicon", "fallback", None, "D05", True),
    ("fallback_no_matches", request(SYNONYM), "malformed_lexicon", "no_matches", None, None, True),
    ("fallback_restricted", request(CLOSED_TERM), "missing_lexicon", "no_matches", None, None, True),
    ("denied", request(NORMAL), "denied", "access_denied", "catalog_access_denied", None, False),
    ("policy_unavailable", request(NORMAL), "missing_access", "unavailable", "access_policy_unavailable", None, False),
    ("index_unavailable", request(NORMAL), "missing_catalog", "unavailable", "catalog_or_index_unavailable", None, False),
)


def arrange(directory, fixture):
    data = directory / "data"
    if fixture == "missing_lexicon":
        (data / "lexicon.json").unlink()
    elif fixture == "malformed_lexicon":
        (data / "lexicon.json").write_text("{", encoding="utf-8")
    elif fixture == "denied":
        edit(data / "access.json", lambda obj: obj.update(decision="denied"))
    elif fixture == "missing_access":
        (data / "access.json").unlink()
    elif fixture == "missing_catalog":
        (data / "catalog.json").unlink()


def handle(config, payload):
    return search.handle(io.BytesIO(payload.encode("utf-8")), config)


def result_id(reply):
    return reply["results"][0]["document_id"] if reply["results"] else None


class SearchTests(unittest.TestCase):
    def test_public_cases(self):
        for identifier, payload, fixture, expected_status, error, top_id, fallback in CASES:
            with self.subTest(case=identifier), TemporaryDirectory() as tmp:
                directory = Path(tmp)
                config = demo(directory)
                arrange(directory, fixture)
                reply = handle(config, payload)
                self.assertEqual(reply["status"], expected_status)
                self.assertEqual(reply.get("error"), error)
                self.assertEqual(result_id(reply), top_id)
                self.assertEqual(reply["fallback"], fallback)
                self.assertLessEqual(len(reply["results"]), 3)
                self.assertNotIn("D99", [h["document_id"] for h in reply["results"]])
                for hit in reply["results"]:
                    self.assertEqual(reply["score_semantics"], "cosine_similarity")
                    self.assertGreater(hit["score"], 0)
                    self.assertLessEqual(hit["score"], 1)
                    self.assertTrue(search.source_available(directory, hit["source_ref"]))

    def test_closed_exact_match_is_detectable_when_explicitly_allowed_in_fixture(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = demo(directory)
            self.assertEqual(handle(config, request(CLOSED_TERM))["results"], [])
            path = directory / "data/sources.md"
            with path.open("a", encoding="utf-8") as file:
                file.write("\n## D99\n\nВымышленная контрольная запись.\n")
            edit(directory / "data/access.json", lambda obj: obj["entries"].update(D99="data/sources.md#d99"))
            self.assertEqual(result_id(handle(config, request(CLOSED_TERM))), "D99")

    def test_source_filter_and_second_access_check(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = demo(directory)
            policy = directory / "data/access.json"
            edit(policy, lambda obj: obj["entries"].update(D05="../somewhere.md", D01="data/missing.md"))
            self.assertEqual(handle(config, request(NORMAL))["status"], "no_matches")
            shutil.copyfile(HERE / "data/access.json", policy)
            cfg = search.load_object(config)
            before = search.load_access(directory, cfg)
            after = {k: v for k, v in before.items() if k != "D05"}
            with patch("search.load_access", side_effect=[before, after]):
                reply = handle(config, request(NORMAL))
            self.assertEqual(result_id(reply), "D01")

    def test_train_idf_is_independent_of_search_records(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = demo(directory)
            baseline = handle(config, request(NORMAL))
            edit(directory / "data/catalog.json",
                 lambda obj: obj["search"][0].update(description="новый лексикон"))
            changed = handle(config, request(NORMAL))
            self.assertEqual(baseline["versions"]["idf_sha256"], changed["versions"]["idf_sha256"])
            self.assertNotEqual(baseline["results"], changed["results"])

    def test_tie_break_and_top_k(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = demo(directory)
            ids = ("D09", "D08", "D07")
            edit(directory / "data/catalog.json", lambda obj: obj["search"].extend(
                {"id": key, "description": "Недостаточное освещение мешает контролю покрытия"} for key in ids))
            edit(directory / "data/access.json", lambda obj: obj["entries"].update(
                {key: "data/sources.md#d05" for key in ids}))
            reply = handle(config, request(NORMAL))
            self.assertEqual([h["document_id"] for h in reply["results"]], ["D05", "D07", "D08"])

    def test_journal_only_contains_operational_metadata(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = demo(directory)
            arrange(directory, "missing_lexicon")
            handle(config, request(NORMAL))
            event = json.loads((directory / "runtime/search.jsonl").read_text())
            self.assertEqual(event["status"], "fallback")
            self.assertEqual(event["fallback_reason"], "lexicon_unavailable")
            self.assertEqual(set(event), {"request_id", "timestamp", "mode", "status", "error",
                                         "fallback_reason", "result_count", "versions"})
            self.assertNotIn(NORMAL, json.dumps(event, ensure_ascii=False))

    def test_invalid_configuration_and_unavailable_journal(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = demo(directory)
            bad_cfg = handle(directory / "absent.json", request(NORMAL))
            self.assertEqual(bad_cfg["error"], "config_unavailable")
            (directory / "runtime").touch()
            reply = handle(config, request(NORMAL))
            self.assertEqual((reply["status"], reply["error"], reply["results"]),
                             ("unavailable", "journal_unavailable", []))

    def test_nonstandard_json_and_invalid_utf8(self):
        with TemporaryDirectory() as tmp:
            config = demo(Path(tmp))
            for payload in (b'"\xff"', b'{"query": NaN}', b'{"query":"a","query":"b"}'):
                with self.subTest(payload=payload):
                    result = search.handle(io.BytesIO(payload), config)
                    self.assertEqual(result["error"], "invalid_json")


def capture_examples():
    records = []
    for identifier, payload, fixture, status, error, top_id, fallback in CASES:
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            cfg = demo(directory)
            arrange(directory, fixture)
            run = subprocess.run([sys.executable, str(HERE / "search.py"), "--config", str(cfg)],
                                 input=payload.encode(), capture_output=True)
            reply = json.loads(run.stdout)
            expected_exit = {"invalid_query": 2, "access_denied": 3, "unavailable": 4}.get(status, 0)
            assert (reply["status"], reply.get("error"), result_id(reply), reply["fallback"], run.returncode) == (
                status, error, top_id, fallback, expected_exit)
            assert not run.stderr
            records.append({
                "case": identifier, "stdin_utf8": payload, "fixture": fixture or None,
                "expected": {"exit_code": expected_exit, "status": status, "error": error,
                             "first_result": top_id, "fallback": fallback},
                "actual": {"exit_code": run.returncode, "response": reply},
            })
    return records


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-examples"]:
        examples = capture_examples()
        (HERE / "results" / "examples.json").write_text(
            json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Captured {len(examples)} CLI responses.")
    else:
        unittest.main()
