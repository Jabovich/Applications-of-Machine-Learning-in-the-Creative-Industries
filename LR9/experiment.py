"""Compare the frozen Kaizen TF-IDF baseline with query-only lexical normalization."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import platform
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parent
SEGMENTS = ("all", "lr6", "paraphrase")


def load_baseline(path):
    spec = spec_from_file_location("lr7_baseline", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def whole_phrase(value):
    return r"(?<!\w)" + re.escape(value) + r"(?!\w)"


class QueryLexicon:
    def __init__(self, rules, normalize):
        self.normalize = normalize
        self.rules = {}
        for row in rules:
            context = row.get("requires_any", [])
            context_pattern = re.compile("|".join(whole_phrase(normalize(x)) for x in context)) if context else None
            for term in row["variants"]:
                term = normalize(term)
                if not term or term in self.rules:
                    raise ValueError(f"Empty or duplicate lexicon variant: {term}")
                self.rules[term] = (row["id"], normalize(row["replacement"]), context_pattern)
        variants = sorted(self.rules, key=lambda term: (-len(term), term))
        self.pattern = re.compile("|".join(whole_phrase(term) for term in variants))

    def rewrite(self, text):
        original = self.normalize(text)
        applied = []

        def replace(match):
            term = match.group()
            rule, target, context = self.rules[term]
            if context is not None and not context.search(original):
                return term
            applied.append(rule)
            return target

        return self.pattern.sub(replace, original), applied


class QueryNormalizedEngine:
    def __init__(self, baseline, lexicon):
        self.baseline = baseline
        self.lexicon = lexicon

    def search(self, text, candidate_ids=None):
        rewritten, _ = self.lexicon.rewrite(text)
        return self.baseline.search(rewritten, candidate_ids)


def summary_by_segment(results, allowed):
    if any(hit["document_id"] not in row["pool_judgments"]
           or row["pool_judgments"][hit["document_id"]] is None
           for row in results for hit in row["pool_hits"]):
        raise ValueError("A judged-pool hit is outside its scored candidates.")
    summary = {}
    for segment in SEGMENTS:
        rows = [r for r in results if segment == "all" or r["segment"] == segment]
        catalog_hits = [h for r in rows for h in r["catalog_hits"]]
        summary[segment] = {
            "queries": len(rows), "mean_ndcg_at_3": mean(r["ndcg_at_k"] for r in rows),
            "mean_recall_at_3": mean(r["recall_at_k"] for r in rows),
            "empty_judged_results": sum(not r["pool_hits"] for r in rows),
            "no_relevant_judged_results": sum(r["recall_at_k"] == 0 for r in rows),
            "below_threshold_judged_hits": sum(h["grade"] < 2 for r in rows for h in r["pool_hits"]),
            "catalog_hits": len(catalog_hits),
            "catalog_numerically_judged": sum(h["grade"] is not None for h in catalog_hits),
            "catalog_scope_violations": sum(h["document_id"] not in allowed for h in catalog_hits),
        }
    return summary


def compare(control, candidate, thresholds):
    deltas = {
        segment: {
            "ndcg_at_3": candidate[segment]["mean_ndcg_at_3"] - control[segment]["mean_ndcg_at_3"],
            "recall_at_3": candidate[segment]["mean_recall_at_3"] - control[segment]["mean_recall_at_3"],
        }
        for segment in SEGMENTS
    }
    checks = {
        "paraphrase_ndcg_improvement": deltas["paraphrase"]["ndcg_at_3"] >= thresholds["paraphrase_ndcg_delta_min"],
        "original_ndcg_preserved": deltas["lr6"]["ndcg_at_3"] >= thresholds["original_ndcg_delta_min"],
        "recall_preserved_in_both_segments": all(
            deltas[s]["recall_at_3"] >= thresholds["recall_delta_min_each_segment"] for s in SEGMENTS[1:]
        ),
        "catalog_scope_respected": candidate["all"]["catalog_scope_violations"] <= thresholds["catalog_violations_max"],
    }
    return {"delta": deltas, "checks": checks, "h1_supported": all(checks.values())}


def check_lexicon(lexicon, rules, docs, partitions):
    train = [text for key, text in docs.items() if partitions[key] == "train"]
    for row in rules:
        term = lexicon.normalize(row["replacement"])
        pattern = re.compile(whole_phrase(term))
        freq = sum(bool(pattern.search(text)) for text in train)
        if freq == 0 or freq != row["train_document_frequency"]:
            raise ValueError(f"Unexpected train evidence for rule {row['id']}")
    probes = {
        "темнота и занавес": ("темнота и занавес", []),
        "ТЕМНО у станка": ("недостаточное освещение у станка", ["L01"]),
        "сварочный пост за занавесом": ("сварочный пост за сварочная штора", ["L04"]),
        "": ("", []),
    }
    for query, expected in probes.items():
        if lexicon.rewrite(query) != expected:
            raise ValueError(f"Lexicon sanity check failed for {query!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--mode", choices=("baseline", "candidate", "compare"), default="compare")
    args = parser.parse_args()
    lr7_dir = args.root / "LR7"
    lr6_dir = args.root / "LR6"
    corpus = args.root / "LR6_private"
    lr7 = load_baseline(lr7_dir / "baseline.py")
    plan = lr7.read_json(HERE / "settings.json")
    lr7.verify_files(HERE, {"lexicon.json": plan["lexicon_sha256"],
                            "experiment_plan.md": plan["plan_sha256"]})
    lr7.verify_files(lr7_dir, plan["lr7_sha256"])
    lr7.verify_files(corpus, {"tfidf_train.json": plan["idf_sha256"]})
    settings = lr7.read_json(lr7_dir / "settings.json")
    lr7.verify_files(corpus, settings["corpus_sha256"])
    lr7.verify_files(lr6_dir, settings["lr6_sha256"])
    if (settings["top_k"] != plan["top_k"] or settings["relevant_min_grade"] != plan["relevant_min_grade"]
            or settings["evaluation_partition"] != plan["selection_split"] or plan["selection_split"] != "validation"
            or settings["data_version"] != plan["data_version"] or settings["seed"] != plan["seed"]):
        raise ValueError("LR7 settings differ from the validation-only experiment plan.")

    lr6 = lr7.load_lr6_module(lr6_dir / "prepare.py")
    documents, partitions = lr7.load_corpus(corpus, settings)
    engine = lr7.SearchEngine(documents, partitions, lr6, settings, lr7.read_json(corpus / "tfidf_train.json"))
    allowed = {key for key, part in partitions.items() if part == plan["selection_split"]}
    if set(engine.ids) != allowed:
        raise ValueError("Search index differs from the allowed validation catalog.")
    queries, judgments = lr7.load_queries(lr6_dir, engine.positions)

    spec = lr7.read_json(HERE / "lexicon.json")
    if spec["version"] != plan["lexicon_version"]:
        raise ValueError("Unexpected lexicon version.")
    lexicon = QueryLexicon(spec["rules"], lr6.normalize)
    check_lexicon(lexicon, spec["rules"], documents, partitions)
    evaluators = {"baseline": engine, "candidate": QueryNormalizedEngine(engine, lexicon)}
    modes = tuple(evaluators) if args.mode == "compare" else (args.mode,)
    summary = {"run_id": plan["run_id"], "partition": plan["selection_split"], "top_k": plan["top_k"],
               "allowed_documents": len(allowed), "lexicon_sha256": plan["lexicon_sha256"],
               "idf_sha256": plan["idf_sha256"], "config_sha256": lr7.digest(HERE / "settings.json"),
               "environment": {"python": platform.python_version(), "numpy": lr7.np.__version__,
                               "scipy": lr7.scipy.__version__, "scikit_learn": lr7.sklearn.__version__,
                               "platform": platform.system()}, "modes": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    full_results = {}
    for mode in modes:
        records = lr7.evaluate(evaluators[mode], queries, judgments, settings)
        if mode == "baseline" and records != lr7.read_json(lr7_dir / "results/validation_baseline_detail.json"):
            raise ValueError("Baseline did not exactly reproduce LR7.")
        full_results[mode] = records
        for record in records:
            text = record["query"]
            rewritten, applied = lexicon.rewrite(text) if mode == "candidate" else (lr6.normalize(text), [])
            record["effective_query"] = rewritten
            record["applied_rules"] = applied
            csv_rows.append((
                mode, record["query_id"], record["segment"], text, rewritten, " ".join(applied),
                record["pool_size"], record["pool_relevant"], record["ndcg_at_k"], record["recall_at_k"],
                " ".join(hit["document_id"] for hit in record["pool_hits"]),
                " ".join(str(hit["grade"]) for hit in record["pool_hits"]),
            ))
        lr6.write_json(args.out / f"validation_{mode}.json", records)
        summary["modes"][mode] = summary_by_segment(records, allowed)
    if args.mode == "compare":
        summary.update(compare(summary["modes"]["baseline"], summary["modes"]["candidate"], plan["thresholds"]))
        summary["changed_judged_ranking"] = [
            a["query_id"] for a, b in zip(full_results["baseline"], full_results["candidate"])
            if [h["document_id"] for h in a["pool_hits"]] != [h["document_id"] for h in b["pool_hits"]]
        ]
    lr6.write_csv(args.out / "validation_by_query.csv",
                  ("mode", "query_id", "segment", "query", "effective_query", "applied_rules",
                   "pool_size", "pool_relevant", "ndcg_at_3", "recall_at_3", "hits", "grades"),
                  csv_rows)
    lr6.write_json(args.out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
