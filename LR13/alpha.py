"""Local walkthrough of a search, its source, and a saved human choice."""

import argparse
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent


def open_source(path, record_id, cfg, refs):
    from search import RequestError

    reference = refs.get(record_id)
    if reference is None:
        raise RequestError("access_denied", "record_unavailable")
    filename, _, anchor = reference.partition("#")
    content = (path.parent / filename).read_text(encoding="utf-8")
    if anchor:
        headings = list(re.finditer(r"(?m)^#{1,2}[ \t]+([^\r\n]+)$", content))
        index = next((i for i, heading in enumerate(headings)
                      if heading.group(1).strip().casefold() == anchor.casefold()), None)
        if index is None:
            raise RequestError("unavailable", "source_section_unavailable")
        first = headings[index].end()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(content)
        content = content[first:end]
    return {"status": "ok", "document_id": record_id, "source_ref": reference,
            "catalog_version": cfg["catalog_version"], "excerpt": content.strip()}


def read_selection(path, event_id, cfg, refs):
    from feedback import row_visible
    from search import RequestError

    db = (path.parent / cfg["feedback_database"]).resolve()
    if not db.is_file():
        raise RequestError("access_denied", "selection_unavailable")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        event = connection.execute(
            "SELECT * FROM feedback WHERE event_id = ? AND action = 'select' AND status = 'recorded'",
            (event_id,),
        ).fetchone()
    if event is None or not row_visible(event, refs, cfg["catalog_version"]):
        raise RequestError("access_denied", "selection_unavailable")
    return {"status": "recorded", "event": dict(event), "model_updated": False}


def search_request(stream, path, simulate_failure):
    from search import handle, validate_config

    if not simulate_failure:
        return handle(stream, path)

    # Preserve relative data paths and exercise the real lexicon-failure path.
    cfg = validate_config(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json",
                            dir=path.parent, delete_on_close=False) as temporary:
        cfg["lexicon"] = Path(temporary.name).name + "/unavailable_lexicon.json"
        json.dump(cfg, temporary, ensure_ascii=False)
        temporary.close()
        return handle(stream, Path(temporary.name))


def dispatch(args):
    import feedback
    import search

    try:
        path = args.config.resolve()
        if args.command == "search":
            return search_request(sys.stdin.buffer, path, args.simulate_failure)
        if args.command == "select":
            payload = json.dumps({"record_id": args.document_id, "action": "select"},
                                 ensure_ascii=False).encode()
            return feedback.handle("submit", BytesIO(payload), path)

        cfg = search.validate_config(path)
        refs = feedback.allowed_refs(path.parent, cfg)
        if args.command == "source":
            return open_source(path, args.document_id, cfg, refs)
        event_id = args.event_id
        if not 0 < event_id < 2**63:
            return feedback.error("invalid_request", "invalid_event_id")
        return read_selection(path, event_id, cfg, refs)
    except search.RequestError as exc:
        return feedback.error(exc.status, exc.code)
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error):
        return feedback.error("unavailable", "local_data_unavailable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("search").add_argument("--simulate-failure", action="store_true")
    commands.add_parser("source").add_argument("document_id")
    commands.add_parser("select").add_argument("document_id")
    commands.add_parser("selection").add_argument("event_id", type=int)
    args = parser.parse_args()
    if args.command == "search":
        print("Ожидание ответа поискового модуля…", file=sys.stderr, flush=True)
    reply = dispatch(args)
    sys.stdout.buffer.write((json.dumps(reply, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    return {"invalid_query": 2, "invalid_request": 2, "access_denied": 3,
            "unavailable": 4, "conflict": 5}.get(reply["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
