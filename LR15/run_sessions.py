"""Replay three specified participant roles on isolated copies of the LR13 CLI."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare_copy(source, destination, expected):
    for name, digest in expected.items():
        original = source / name
        if fingerprint(original) != digest:
            raise ValueError(f"LR13 file differs from the protocol: {name}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
    if (destination / "runtime").exists():
        raise ValueError("The simulation must start without an existing journal.")


def execute(step_id, command, payload, directory):
    start = perf_counter()
    call = subprocess.run([sys.executable, "alpha.py", *command], cwd=directory,
                          input=(json.dumps(payload, ensure_ascii=False) + "\n").encode()
                          if payload is not None else b"",
                          capture_output=True, timeout=30)
    duration = round(perf_counter() - start, 6)
    response = json.loads(call.stdout)
    return {"id": step_id, "command": ["python", "alpha.py", *command], "input": payload,
            "status": response["status"], "exit_code": call.returncode,
            "technical_elapsed_seconds": duration, "response": response,
            "stderr": call.stderr.decode("utf-8")}


def contains_d03(results):
    return any(r["document_id"] == "D03" for r in results)


def completed(task, trace):
    responses = [s for s in trace if "response" in s]
    if not responses:
        return False
    start = responses[0]["response"]
    if task == "T2":
        return start["status"] == "no_matches" and any(
            contains_d03(s["response"].get("results", [])) for s in responses[1:])
    if not contains_d03(start.get("results", [])):
        return False
    source = [s["response"] for s in responses if s["command"][2] == "source" and s["status"] == "ok"]
    selected = [s["response"] for s in responses if s["command"][2] == "select" and s["status"] == "recorded"]
    confirmed = [s["response"] for s in responses if s["command"][2] == "selection" and s["status"] == "recorded"]
    return bool(source and source[0]["document_id"] == "D03" and selected and confirmed
                and selected[0] == confirmed[0] and confirmed[0]["event"]["record_id"] == "D03")


def run_task(name, steps, directory):
    trace = []
    cues = []
    event = None
    for step in steps:
        if "simulated_moderator_cue" in step:
            cue = {"id": step["id"], "after_step": trace[-1]["id"],
                   "text": step["simulated_moderator_cue"]}
            cues.append(cue)
            continue
        command = step["command"]
        if "<event_id>" in command:
            if event is None:
                trace.append({"id": step["id"], "technical_skip": "no_saved_event"})
                continue
            command = [str(event) if arg == "<event_id>" else arg for arg in command]
        result = execute(step["id"], command, step.get("input"), directory)
        trace.append(result)
        if command[0] == "select" and result["status"] == "recorded":
            event = result["response"]["event"]["event_id"]

    success = completed(name, trace)
    result = ("completed_with_cue" if cues else "completed_without_cue") if success else "not_completed"
    elapsed = round(sum(s.get("technical_elapsed_seconds", 0) for s in trace), 6)
    return {"outcome_in_scripted_scenario": result, "technical_elapsed_seconds": elapsed,
            "cli_trace": trace, "simulated_moderator_cues": cues}


def run(plan, source):
    sessions = []
    for session in plan["sessions"]:
        with TemporaryDirectory(prefix="lr15-") as temporary:
            directory = Path(temporary)
            prepare_copy(source, directory, plan["source_sha256"])
            tasks = {task: run_task(task, session["tasks"][task], directory) for task in ("T1", "T2")}
            if any(fingerprint(directory / name) != digest for name, digest in plan["source_sha256"].items()):
                raise ValueError("The LR13 code, configuration or catalogue changed.")
            sessions.append({"id": session["id"], "simulated_profile": session["profile"],
                             "fresh_demo_copy": True, "tasks": tasks,
                             "simulated_debrief": session["simulated_debrief"]})
    return {"method": plan["method"], "human_participants": 0,
            "catalog_version": plan["catalog_version"], "source_sha256": plan["source_sha256"],
            "sessions": sessions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr13", type=Path, default=HERE.parent / "LR13")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "session_trace.json")
    args = parser.parse_args()
    plan = json.loads((HERE / "session_plan.json").read_text(encoding="utf-8"))
    data = run(plan, args.lr13.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for session in data["sessions"]:
        summary = " / ".join(f"{key}: {item['outcome_in_scripted_scenario']} ({item['technical_elapsed_seconds']:.2f}s)"
                             for key, item in session["tasks"].items())
        print(f"{session['id']} {summary}")


if __name__ == "__main__":
    main()
