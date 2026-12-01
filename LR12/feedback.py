"""Record and review local feedback without writing to the search catalogue."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys

from search import RequestError, load_access, load_catalog, source_available, strict_json, validate_config

HERE = Path(__file__).resolve().parent
ACTIONS = frozenset({"select", "reject", "correct", "escalate"})
QUEUE_ACTIONS = frozenset({"correct", "escalate"})
DECISIONS = {"approve": "approved", "reject": "rejected"}
EXIT_CODES = {"invalid_request": 2, "access_denied": 3, "unavailable": 4, "conflict": 5}
SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    event_id INTEGER PRIMARY KEY,
    catalog_version TEXT NOT NULL,
    record_id TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    action TEXT NOT NULL CHECK(action IN ('select','reject','correct','escalate')),
    role TEXT NOT NULL CHECK(role = 'author_demo'),
    proposed_description TEXT,
    reason TEXT,
    status TEXT NOT NULL CHECK(status IN ('recorded','pending_review','approved','rejected')),
    created_at TEXT NOT NULL,
    reviewer_role TEXT CHECK(reviewer_role = 'reviewer_demo'),
    review_reason TEXT,
    reviewed_at TEXT,
    CHECK((action = 'correct') = (proposed_description IS NOT NULL)),
    CHECK(action <> 'escalate' OR reason IS NOT NULL),
    CHECK(
        (status IN ('approved','rejected') AND reviewer_role IS NOT NULL
         AND review_reason IS NOT NULL AND reviewed_at IS NOT NULL)
        OR
        (status IN ('recorded','pending_review') AND reviewer_role IS NULL
         AND review_reason IS NULL AND reviewed_at IS NULL)
    )
)"""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def invalid(code):
    return RequestError("invalid_request", code)


def read_feedback(stream, cfg):
    limit = cfg["max_request_bytes"]
    body = stream.read(limit + 1)
    if len(body) > limit:
        raise invalid("request_too_large")
    try:
        request = strict_json(body.decode("utf-8"))
    except (ValueError, RecursionError):
        raise invalid("invalid_json") from None
    if not isinstance(request, dict):
        raise invalid("object_required")
    return request


def get_text(request, field, limit, required=False):
    if field not in request and not required:
        return None
    value = request.get(field)
    if (not isinstance(value, str) or not value.strip()
            or len(value.strip()) > limit or not all(ch.isprintable() for ch in value.strip())):
        raise invalid(f"invalid_{field}")
    return value.strip()


def submit_values(payload, limit):
    action = payload.get("action")
    if not isinstance(action, str) or action not in ACTIONS:
        raise invalid("invalid_action")
    fields = {"record_id", "action"}
    if action != "select":
        fields.add("reason")
    if action == "correct":
        fields.add("proposed_description")
    if payload.keys() - fields:
        raise invalid("unexpected_field")
    return (
        get_text(payload, "record_id", 64, required=True), action,
        get_text(payload, "proposed_description", limit, required=action == "correct"),
        get_text(payload, "reason", limit, required=action == "escalate"),
    )


def review_values(payload, limit):
    if payload.keys() - {"event_id", "decision", "reason"}:
        raise invalid("unexpected_field")
    event_id = payload.get("event_id")
    decision = payload.get("decision")
    if type(event_id) is not int or not 0 < event_id < 2**63:
        raise invalid("invalid_event_id")
    if not isinstance(decision, str) or decision not in DECISIONS:
        raise invalid("invalid_decision")
    return event_id, DECISIONS[decision], get_text(payload, "reason", limit, required=True)


def allowed_refs(base, cfg):
    refs = load_access(base, cfg)
    try:
        _, catalogue = load_catalog(base, cfg)
    except (OSError, ValueError, RecursionError):
        raise RequestError("unavailable", "catalog_unavailable") from None
    if not refs.keys() <= catalogue.keys():
        raise RequestError("unavailable", "access_policy_unavailable")
    return {key: ref for key, ref in refs.items() if source_available(base, ref)}


def row_visible(row, refs, version):
    return row["catalog_version"] == version and refs.get(row["record_id"]) == row["source_ref"]


def submit(db, version, refs, values):
    record_id, action, proposed, reason = values
    if record_id not in refs:
        raise RequestError("access_denied", "record_unavailable")
    status = "pending_review" if action in QUEUE_ACTIONS else "recorded"
    cursor = db.execute(
        """INSERT INTO feedback
           (catalog_version, record_id, source_ref, action, role, proposed_description, reason, status, created_at)
           VALUES (?, ?, ?, ?, 'author_demo', ?, ?, ?, ?)""",
        (version, record_id, refs[record_id], action, proposed, reason, status, utc_now()),
    )
    event = db.execute("SELECT * FROM feedback WHERE event_id = ?", (cursor.lastrowid,)).fetchone()
    return {"status": status, "event": dict(event), "model_updated": False}


def review(db, version, refs, values):
    event_id, status, reason = values
    # Lock the transition so overlapping reviewers cannot both resolve one event.
    db.execute("BEGIN IMMEDIATE")
    event = db.execute("SELECT * FROM feedback WHERE event_id = ?", (event_id,)).fetchone()
    if event is None or not row_visible(event, refs, version):
        raise RequestError("access_denied", "event_unavailable")
    if event["status"] != "pending_review":
        raise RequestError("conflict", "event_not_pending")
    db.execute(
        """UPDATE feedback SET status = ?, reviewer_role = 'reviewer_demo',
           review_reason = ?, reviewed_at = ? WHERE event_id = ?""",
        (status, reason, utc_now(), event_id),
    )
    event = db.execute("SELECT * FROM feedback WHERE event_id = ?", (event_id,)).fetchone()
    return {"status": status, "event": dict(event), "model_updated": False}


def pending(db, version, refs):
    rows = db.execute(
        "SELECT * FROM feedback WHERE catalog_version = ? AND status = 'pending_review' ORDER BY event_id",
        (version,),
    )
    return {"status": "ok", "role": "reviewer_demo",
            "events": [dict(row) for row in rows if row_visible(row, refs, version)],
            "model_updated": False}


def error(status, code):
    return {"status": status, "error": code, "model_updated": False}


def handle(command, stream, path):
    try:
        path = path.resolve()
        cfg = validate_config(path)
        db_path = cfg.get("feedback_database")
        limit = cfg.get("feedback_max_text_chars")
        if not isinstance(db_path, str) or not db_path.strip() or type(limit) is not int or limit < 1:
            raise ValueError("Invalid feedback configuration")
    except (OSError, ValueError, RuntimeError):
        return error("unavailable", "config_unavailable")

    try:
        if command == "submit":
            values = submit_values(read_feedback(stream, cfg), limit)
        elif command == "review":
            values = review_values(read_feedback(stream, cfg), limit)
        refs = allowed_refs(path.parent, cfg)
        database = path.parent / db_path
        database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database, timeout=5.0)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute(SCHEMA)
            version = cfg["catalog_version"]
            if command == "submit":
                return submit(db, version, refs, values)
            if command == "review":
                return review(db, version, refs, values)
            return pending(db, version, refs)
    except RequestError as exc:
        return error(exc.status, exc.code)
    except (OSError, sqlite3.Error):
        return error("unavailable", "feedback_storage_unavailable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("submit", "review", "pending"))
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    response = handle(args.command, sys.stdin.buffer, args.config)
    sys.stdout.buffer.write((json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8"))
    return EXIT_CODES.get(response["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
