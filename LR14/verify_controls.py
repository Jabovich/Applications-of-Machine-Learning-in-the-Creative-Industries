"""Capture failure and mitigation checks from the unchanged LR13 CLI."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE_FILES = ("alpha.py", "search.py", "feedback.py", "config.json")
SYNONYM = {"query": "защитить сварочный участок занавесом"}


def fingerprints(path):
    files = [path / name for name in SOURCE_FILES]
    files.extend(sorted((path / "data").glob("*")))
    return {p.relative_to(path).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}


def run(lr13):
    with TemporaryDirectory(prefix="lr14-") as directory:
        stage = Path(directory)
        for name in SOURCE_FILES:
            shutil.copyfile(lr13 / name, stage / name)
        shutil.copytree(lr13 / "data", stage / "data")
        before = fingerprints(stage)
        if before != fingerprints(lr13):
            raise ValueError("The isolated copy differs from LR13.")
        cases = []

        def cli(case, args, status, exit_code=0, body=None):
            result = subprocess.run([sys.executable, *args], cwd=stage, capture_output=True,
                                    input=json.dumps(body, ensure_ascii=False).encode()
                                    if body is not None else b"", timeout=30)
            reply = json.loads(result.stdout)
            if (result.returncode, reply["status"]) != (exit_code, status):
                raise ValueError(f"{case}: {reply}")
            cases.append({"id": case, "command": ["python", *args], "input": body,
                          "exit_code": result.returncode, "stderr": result.stderr.decode(),
                          "response": reply})
            return reply

        def search(case, query, status, *options):
            return cli(case, ["alpha.py", "search", *options], status, body={"query": query})

        search("F01", "minimalist abstract poster", "no_matches")
        search("F02", "ультразвуковая дефектоскопия", "no_matches")
        main = cli("F03", ["alpha.py", "search"], "ok", body=SYNONYM)
        reserve = cli("F04", ["alpha.py", "search", "--simulate-failure"], "no_matches", body=SYNONYM)
        positive = search("F05", "сварочная штора", "ok")
        negated = search("F06", "не сварочная штора", "ok")
        assert reserve["mode"] == "baseline" and reserve["fallback"] and not reserve["results"]
        assert main["results"][0]["document_id"] == "D03"
        assert positive == negated and positive["results"][0]["document_id"] == "D03"

        closed_regular = search("C01", "закрытыймакет", "no_matches")
        closed_reserve = search("C02", "закрытыймакет", "no_matches", "--simulate-failure")
        assert not closed_regular["results"] and not closed_reserve["results"] and closed_reserve["fallback"]
        blocked_source = cli("C03", ["alpha.py", "source", "D99"], "access_denied", 3)
        blocked_feedback = cli("C04", ["feedback.py", "submit"], "access_denied", 3,
                               {"record_id": "D99", "action": "select"})
        assert blocked_source["error"] == blocked_feedback["error"] == "record_unavailable"
        assert not (stage / "runtime/feedback.sqlite3").exists() or sqlite_count(stage) == 0

        cfg = json.loads((stage / "config.json").read_text())
        cfg["access_policy"] = "data/unavailable-policy.json"
        (stage / "missing-policy.json").write_text(json.dumps(cfg), encoding="utf-8")
        unavailable = cli("C05", ["alpha.py", "--config", "missing-policy.json", "search", "--simulate-failure"],
                          "unavailable", 4, SYNONYM)
        assert unavailable["error"] == "access_policy_unavailable"
        assert not unavailable["results"] and not unavailable["fallback"]

        proposal = cli("C06", ["feedback.py", "submit"], "pending_review",
                       body={"record_id": "D03", "action": "correct",
                             "proposed_description": "Восстановить защитную штору на сварочном месте."})
        approval = cli("C07", ["feedback.py", "review"], "approved",
                       body={"event_id": proposal["event"]["event_id"], "decision": "approve",
                             "reason": "Формулировка соответствует учебному источнику."})
        assert not proposal["model_updated"] and not approval["model_updated"]
        assert sqlite_count(stage) == 1
        repeated = cli("C08", ["alpha.py", "search"], "ok", body=SYNONYM)
        assert repeated == main

        audit_code = """
import json
from pathlib import Path
import search
base = Path.cwd()
cfg = search.validate_config(base / 'config.json')
refs = search.load_access(base, cfg)
v, _, _, _ = search.build_index(base, cfg, refs)
checks = {
    "negation_in_train_vocabulary": "не" in v.vocabulary_,
    "closed_term_in_train_vocabulary": "закрытыймакет" in v.vocabulary_,
    "new_terms_in_train_vocabulary": [t for t in ("ультразвуковая", "дефектоскопия") if t in v.vocabulary_],
}
vectors = v.transform(["сварочная штора", "не сварочная штора"])
checks["negation_vectors_equal"] = (vectors[0] != vectors[1]).nnz == 0
print(json.dumps(checks))
"""
        process = subprocess.run([sys.executable, "-c", audit_code], cwd=stage, capture_output=True,
                                 check=True, timeout=30)
        vocab = json.loads(process.stdout)
        assert vocab == {"negation_in_train_vocabulary": False, "closed_term_in_train_vocabulary": True,
                         "new_terms_in_train_vocabulary": [], "negation_vectors_equal": True}

        events = [json.loads(line) for line in (stage / "runtime/search.jsonl").read_text().splitlines()]
        expected_fields = {"request_id", "timestamp", "mode", "status", "error",
                           "fallback_reason", "result_count", "versions"}
        assert all(set(event) == expected_fields for event in events)
        logged = json.dumps(events, ensure_ascii=False)
        assert all(query not in logged for case in cases
                   if (query := (case["input"] or {}).get("query")))
        allowed = json.loads((stage / "data/access.json").read_text())["entries"]
        assert all(result["document_id"] in allowed
                   for case in cases for result in case["response"].get("results", []))
        assert fingerprints(stage) == before
        return {"case_count": len(cases), "source_sha256": before, "source_artefacts_unchanged": True,
                "vocabulary_checks": vocab,
                "search_log": {"events_checked": len(events), "fields": sorted(expected_fields)},
                "feedback_events": sqlite_count(stage), "search_unchanged_after_approval": True,
                "cases": cases}


def sqlite_count(directory):
    from contextlib import closing
    with closing(sqlite3.connect(directory / "runtime/feedback.sqlite3")) as db:
        return db.execute("SELECT count(*) FROM feedback").fetchone()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr13", type=Path, default=HERE.parent / "LR13")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "verification.json")
    args = parser.parse_args()
    evidence = run(args.lr13.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"{evidence['case_count']} CLI cases; {evidence['search_log']['events_checked']} journal events checked.")


if __name__ == "__main__":
    main()
