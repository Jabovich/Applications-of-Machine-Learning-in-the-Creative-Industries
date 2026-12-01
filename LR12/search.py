"""Read one JSON request from stdin and search a local catalogue."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata
from uuid import uuid4

from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent


class RequestError(Exception):
    def __init__(self, status, code):
        super().__init__(code)
        self.status = status
        self.code = code


def strict_json(text):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON member")
        return result

    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)


def load_object(path):
    obj = strict_json(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def text_field(value):
    return isinstance(value, str) and bool(value.strip())


def normalize(text):
    # Same fixed normalization as the corpus preparation in LR6.
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(text.split())


def whole_phrase(term):
    return r"(?<!\w)" + re.escape(term) + r"(?!\w)"


class QueryLexicon:
    # LR9's one-pass, whole-expression and optional context rules.
    def __init__(self, rules):
        self.rules = {}
        if not isinstance(rules, list) or not rules:
            raise ValueError("Missing lexicon rules")
        for rule in rules:
            if not isinstance(rule, dict):
                raise ValueError("Invalid lexicon rule")
            variants = rule.get("variants")
            contexts = rule.get("requires_any", [])
            if (not text_field(rule.get("id")) or not text_field(rule.get("replacement"))
                    or not isinstance(variants, list) or not variants
                    or not all(text_field(v) for v in variants)
                    or not isinstance(contexts, list) or not all(text_field(c) for c in contexts)):
                raise ValueError("Invalid lexicon rule")
            context = re.compile("|".join(whole_phrase(normalize(c)) for c in contexts)) if contexts else None
            for value in variants:
                term = normalize(value)
                if term in self.rules:
                    raise ValueError("Duplicate lexicon variant")
                self.rules[term] = (normalize(rule["replacement"]), context)
        ordered = sorted(self.rules, key=lambda term: (-len(term), term))
        self.pattern = re.compile("|".join(whole_phrase(term) for term in ordered))

    def rewrite(self, query):
        original = normalize(query)

        def replace(match):
            term = match.group()
            replacement, context = self.rules[term]
            return replacement if context is None or context.search(original) else term

        return self.pattern.sub(replace, original)


def validate_config(path):
    cfg = load_object(path)
    for name in ("model_version", "catalog_version", "lexicon_version", "catalog",
                 "access_policy", "lexicon", "journal"):
        if not text_field(cfg.get(name)):
            raise ValueError(f"Missing configuration field: {name}")
    for name in ("top_k", "max_query_chars", "max_request_bytes"):
        if type(cfg.get(name)) is not int or cfg[name] < 1:
            raise ValueError(f"Invalid configuration field: {name}")
    tfidf = cfg.get("tfidf")
    if (cfg["top_k"] > 3 or not isinstance(tfidf, dict)
            or type(tfidf.get("min_df")) is not int or tfidf["min_df"] < 1
            or tfidf.get("ngram_range") != [1, 2]):
        raise ValueError("Invalid search configuration")
    return cfg


def read_query(stream, cfg):
    limit = cfg["max_request_bytes"]
    body = stream.read(limit + 1)
    if len(body) > limit:
        raise RequestError("invalid_query", "request_too_large")
    try:
        obj = strict_json(body.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        raise RequestError("invalid_query", "invalid_json") from None
    if not isinstance(obj, dict):
        raise RequestError("invalid_query", "object_required")
    query = obj.get("query")
    if not isinstance(query, str):
        raise RequestError("invalid_query", "query_must_be_string")
    query = query.strip()
    if not query:
        raise RequestError("invalid_query", "empty_query")
    if len(query) > cfg["max_query_chars"]:
        raise RequestError("invalid_query", "query_too_long")
    return query


def load_access(base, cfg):
    try:
        policy = load_object(base / cfg["access_policy"])
    except (OSError, ValueError, RecursionError):
        raise RequestError("unavailable", "access_policy_unavailable") from None
    if policy.get("catalog_version") != cfg["catalog_version"]:
        raise RequestError("unavailable", "access_policy_unavailable")
    if policy.get("decision") == "denied":
        raise RequestError("access_denied", "catalog_access_denied")
    entries = policy.get("entries")
    if (policy.get("decision") != "allowed" or not isinstance(entries, dict)
            or not all(text_field(key) and text_field(ref) for key, ref in entries.items())):
        raise RequestError("unavailable", "access_policy_unavailable")
    return entries


def source_available(base, reference):
    filename, marker, anchor = reference.partition("#")
    if (not filename or any(c in filename for c in "\\:%?") or not filename.isprintable()
            or (marker and not re.fullmatch(r"[A-Za-z0-9_-]+", anchor))):
        return False
    path = Path(filename)
    if path.is_absolute() or ".." in path.parts:
        return False
    try:
        resolved = (base / path).resolve()
        return resolved.is_relative_to(base) and resolved.is_file()
    except (OSError, ValueError, RuntimeError):
        return False


def catalog_part(records):
    if not isinstance(records, list):
        raise ValueError("Invalid catalogue partition")
    result = {}
    for row in records:
        if (not isinstance(row, dict) or not text_field(row.get("id"))
                or not text_field(row.get("description")) or row["id"] in result):
            raise ValueError("Invalid or duplicate document")
        result[row["id"]] = normalize(row["description"])
    return result


def load_catalog(base, cfg):
    obj = load_object(base / cfg["catalog"])
    if obj.get("version") != cfg["catalog_version"]:
        raise ValueError("Unexpected catalogue version")
    train = catalog_part(obj.get("train"))
    documents = catalog_part(obj.get("search"))
    if not train or train.keys() & documents.keys():
        raise ValueError("Train IDs must be distinct from searchable IDs")
    return train, documents


def build_index(base, cfg, allowed_refs):
    train, documents = load_catalog(base, cfg)
    if not allowed_refs.keys() <= documents.keys():
        raise RequestError("unavailable", "access_policy_unavailable")
    ids = [key for key in sorted(allowed_refs) if source_available(base, allowed_refs[key])]

    params = cfg["tfidf"]
    vectorizer = TfidfVectorizer(
        lowercase=False, token_pattern=r"(?u)\b\w+\b", ngram_range=tuple(params["ngram_range"]),
        min_df=params["min_df"], norm="l2", smooth_idf=True,
    )
    vectorizer.fit(train.values())
    weights = {
        "terms": vectorizer.get_feature_names_out().tolist(),
        "idf": vectorizer.idf_.tolist(),
    }
    fingerprint = sha256(json.dumps(weights, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    index = vectorizer.transform([documents[key] for key in ids]) if ids else None
    return vectorizer, ids, index, fingerprint


def select_query(base, cfg, query):
    try:
        lexicon = load_object(base / cfg["lexicon"])
        if lexicon.get("version") != cfg["lexicon_version"]:
            raise ValueError("Unexpected lexicon version")
        return QueryLexicon(lexicon.get("rules")).rewrite(query), False
    except (OSError, ValueError, RecursionError, re.error):
        return normalize(query), True


def search(base, cfg, query):
    allowed = load_access(base, cfg)
    try:
        vectorizer, ids, index, fingerprint = build_index(base, cfg, allowed)
    except (OSError, ValueError, RecursionError):
        raise RequestError("unavailable", "catalog_or_index_unavailable") from None

    effective, fallback = select_query(base, cfg, query)
    vector = vectorizer.transform([effective])
    scored = []
    if index is not None and vector.nnz:
        similarities = (index @ vector.T).tocoo()
        scored = sorted(((ids[i], min(1.0, float(score))) for i, score in
                         zip(similarities.row, similarities.data) if score > 0),
                        key=lambda item: (-item[1], item[0]))

    current = load_access(base, cfg)
    results = []
    for key, score in scored:
        if current.get(key) == allowed[key] and source_available(base, allowed[key]):
            results.append({"document_id": key, "score": score, "source_ref": allowed[key]})
            if len(results) == cfg["top_k"]:
                break
    return {
        "status": ("fallback" if fallback else "ok") if results else "no_matches",
        "mode": "baseline" if fallback else "lexicon",
        "versions": {"model": cfg["model_version"], "catalog": cfg["catalog_version"],
                     "lexicon": None if fallback else cfg["lexicon_version"], "idf_sha256": fingerprint},
        "score_semantics": "cosine_similarity",
        "fallback": fallback,
        "fallback_reason": "lexicon_unavailable" if fallback else None,
        "human_decision_required": True,
        "results": results,
    }


def journal(base, cfg, reply):
    path = base / cfg["journal"]
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "request_id": uuid4().hex, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": reply["mode"], "status": reply["status"], "error": reply.get("error"),
        "fallback_reason": reply.get("fallback_reason"), "result_count": len(reply["results"]),
        "versions": reply["versions"],
    }
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False) + "\n")


def error_response(status, code, cfg=None):
    cfg = cfg or {}
    return {
        "status": status,
        "error": code,
        "mode": None,
        "versions": {"model": cfg.get("model_version"), "catalog": cfg.get("catalog_version"),
                     "lexicon": None, "idf_sha256": None},
        "score_semantics": "cosine_similarity",
        "fallback": False,
        "fallback_reason": None,
        "human_decision_required": False,
        "results": [],
    }


def handle(stream, config_path):
    try:
        config_path = config_path.resolve()
        cfg = validate_config(config_path)
    except (OSError, ValueError, RuntimeError):
        return error_response("unavailable", "config_unavailable")
    base = config_path.parent
    try:
        result = search(base, cfg, read_query(stream, cfg))
    except RequestError as exc:
        result = error_response(exc.status, exc.code, cfg)
    try:
        journal(base, cfg, result)
    except OSError:
        return error_response("unavailable", "journal_unavailable", cfg)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    result = handle(sys.stdin.buffer, args.config)
    # Write UTF-8 regardless of the user's terminal code page.
    sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    return {"invalid_query": 2, "access_denied": 3, "unavailable": 4}.get(result["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
