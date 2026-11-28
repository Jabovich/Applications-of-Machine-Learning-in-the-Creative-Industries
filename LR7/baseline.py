"""Run the Kaizen LR7 TF-IDF baseline on the fixed LR6 validation protocol."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import platform
from statistics import mean
import sys

import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def unique_rows(path, key):
    records = {}
    for row in rows(path):
        value = row[key]
        if not value or value in records:
            raise ValueError(f"Invalid or duplicate {key} in {path.name}")
        records[value] = row
    return records


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_files(directory, expected):
    for name, expected_digest in expected.items():
        if digest(directory / name) != expected_digest:
            raise ValueError(f"File does not match the frozen LR7 snapshot: {name}")


def load_lr6_module(path):
    spec = spec_from_file_location("kaizen_lr6_prepare", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_corpus(directory, settings):
    assignments = unique_rows(directory / "split.csv", "document_id")
    counts = Counter(row["partition"] for row in assignments.values())
    manifest = read_json(directory / "manifest.json")
    if (manifest["version"] != settings["data_version"]
            or manifest["source_sha256"] != settings["registry_sha256"]
            or counts != {name: data["documents"] for name, data in manifest["partitions"].items()}):
        raise ValueError("LR6 corpus version, source or partition counts differ.")
    fit_partition = settings["fit_partition"]
    eval_partition = settings["evaluation_partition"]
    eligible = {key: row["partition"] for key, row in assignments.items()
                if row["partition"] in {fit_partition, eval_partition}}
    docs = {row["document_id"]: row["description"] for row in rows(directory / "clean.csv")
            if row["document_id"] in eligible}
    if docs.keys() != eligible.keys() or not all(docs.values()):
        raise ValueError("Clean and split have mismatched IDs or empty descriptions.")
    return docs, eligible


class SearchEngine:
    def __init__(self, documents, partitions, lr6, settings, frozen_tfidf):
        self.normalize = lr6.normalize
        self.vectorizer = lr6.fit_train_tfidf(documents, partitions)
        if (self.vectorizer.get_feature_names_out().tolist() != frozen_tfidf["terms"]
                or not np.array_equal(self.vectorizer.idf_, frozen_tfidf["idf"])):
            raise ValueError("Refitted train TF-IDF differs from LR6.")
        self.ids = sorted(key for key, split in partitions.items()
                          if split == settings["evaluation_partition"])
        self.positions = {key: index for index, key in enumerate(self.ids)}
        self.matrix = self.vectorizer.transform([documents[key] for key in self.ids])
        self.top_k = settings["top_k"]

    def search(self, text, candidate_ids=None):
        text = self.normalize(text)
        query = self.vectorizer.transform([text])
        tokenizer = self.vectorizer.build_tokenizer()
        unknown = sorted(set(tokenizer(text)) - self.vectorizer.vocabulary_.keys())
        hits = []
        if query.nnz:
            if candidate_ids is None:
                candidate_ids = self.ids
            indexes = [self.positions[key] for key in candidate_ids]
            scores = (self.matrix[indexes] @ query.T).tocoo()
            ranked = sorted(((candidate_ids[i], float(score)) for i, score in
                             zip(scores.row, scores.data) if score > 0),
                            key=lambda hit: (-hit[1], hit[0]))
            hits = [{"document_id": key, "cosine": score} for key, score in ranked[:self.top_k]]
        return {"query": text, "known_features": query.nnz, "unknown_tokens": unknown,
                "hits": hits}


def load_queries(lr6_dir, validation_ids, paraphrases):
    references = unique_rows(lr6_dir / "queries.csv", "query_id")
    alternatives = {row["query_id"]: row for row in paraphrases}
    if len(alternatives) != len(paraphrases) or "" in alternatives:
        raise ValueError("Invalid or duplicate paraphrase ID.")
    if references.keys() & alternatives.keys():
        raise ValueError("Query IDs overlap.")
    if any(row["reference_query_id"] not in references for row in alternatives.values()):
        raise ValueError("Unknown reference query for a paraphrase.")
    grades = {key: {} for key in references}
    for row in unique_rows(lr6_dir / "results/annotations_final.csv", "pair_id").values():
        grade = row["final_label"]
        doc_id = row["document_id"]
        query_grades = grades[row["query_id"]]
        if doc_id not in validation_ids or doc_id in query_grades or grade not in {"0", "1", "2", "3", "NA"}:
            raise ValueError("Invalid judgment or judgment outside validation.")
        query_grades[doc_id] = None if grade == "NA" else int(grade)
    queries = [(key, key, "lr6", row["query"]) for key, row in references.items()]
    queries.extend((key, row["reference_query_id"], "paraphrase", row["query"])
                   for key, row in alternatives.items())
    return queries, grades


def dcg(grades):
    return sum((2 ** grade - 1) / math.log2(rank + 1)
               for rank, grade in enumerate(grades, start=1))


def calculate_metrics(hits, grades, top_k, relevant_min_grade):
    ideal = dcg(sorted(grades.values(), reverse=True)[:top_k])
    relevant = sum(grade >= relevant_min_grade for grade in grades.values())
    if not ideal or not relevant:
        raise ValueError("Every evaluated pool needs an eligible relevant document.")
    ranked = [grades[hit["document_id"]] for hit in hits[:top_k]]
    return dcg(ranked) / ideal, sum(grade >= relevant_min_grade for grade in ranked) / relevant


def label_hits(hits, grades, min_grade):
    labeled = []
    for hit in hits:
        key = hit["document_id"]
        grade = grades.get(key)
        if key not in grades:
            status = "unjudged"
        elif grade is None:
            status = "insufficient"
        elif grade >= min_grade:
            status = "relevant"
        else:
            status = "below_relevance_threshold"
        labeled.append({**hit, "grade": grade, "label_status": status})
    return labeled


def evaluate(engine, queries, judgments, settings):
    results = []
    for key, reference, segment, text in queries:
        all_grades = judgments[reference]
        grades = {doc_id: grade for doc_id, grade in all_grades.items() if grade is not None}
        pool = engine.search(text, list(grades))
        catalog = engine.search(text)
        top_k = settings["top_k"]
        threshold = settings["relevant_min_grade"]
        ndcg, recall = calculate_metrics(pool["hits"], grades, top_k, threshold)
        results.append({
            "query_id": key, "reference_query_id": reference, "segment": segment, "query": text,
            "pool_size": len(grades), "pool_relevant": sum(g >= threshold for g in grades.values()),
            "ndcg_at_k": ndcg, "recall_at_k": recall,
            "query_known_features": pool["known_features"], "unknown_tokens": pool["unknown_tokens"],
            "pool_judgments": all_grades, "pool_hits": label_hits(pool["hits"], all_grades, threshold),
            "catalog_hits": label_hits(catalog["hits"], all_grades, threshold),
        })
    return results


def save_results(output, results, settings, settings_digest, lr6, catalog_size):
    output.mkdir(parents=True, exist_ok=True)
    lr6.write_json(output / "validation_baseline_detail.json", results)
    fields = ("query_id", "reference_query_id", "segment", "query", "pool_size", "pool_relevant",
              "ndcg_at_k", "recall_at_k", "query_known_features")
    lr6.write_csv(output / "validation_baseline.csv", fields + ("pool_hits", "pool_grades"),
                  ([row[k] for k in fields] + [
                      " ".join(hit["document_id"] for hit in row["pool_hits"]),
                      " ".join(str(hit["grade"]) for hit in row["pool_hits"]),
                  ] for row in results))
    summary = {"partition": settings["evaluation_partition"], "top_k": settings["top_k"],
               "relevant_min_grade": settings["relevant_min_grade"], "catalog_size": catalog_size,
               "settings_sha256": settings_digest, "segments": {}}
    for segment in ("lr6", "paraphrase"):
        items = [row for row in results if row["segment"] == segment]
        catalog_hits = [hit for row in items for hit in row["catalog_hits"]]
        summary["segments"][segment] = {
            "queries": len(items),
            "mean_ndcg_at_k": mean(row["ndcg_at_k"] for row in items),
            "mean_recall_at_k": mean(row["recall_at_k"] for row in items),
            "empty_pool_results": sum(not row["pool_hits"] for row in items),
            "catalog_returned_hits": len(catalog_hits),
            "catalog_hits_with_numeric_grade": sum(hit["grade"] is not None for hit in catalog_hits),
        }
    lr6.write_json(output / "summary.json", summary)
    lr6.write_json(output / "environment.json", {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "platform": platform.system(),
    })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=HERE.parent / "Kaizen_LR6_private")
    parser.add_argument("--lr6", type=Path, default=HERE.parent / "Kaizen_LR6")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--out", type=Path, default=HERE / "results")
    search = commands.add_parser("search")
    search.add_argument("--query", required=True)
    args = parser.parse_args()

    settings_path = HERE / "settings.json"
    settings = read_json(settings_path)
    verify_files(args.corpus, settings["corpus_sha256"])
    verify_files(args.lr6, settings["lr6_sha256"])
    lr6 = load_lr6_module(args.lr6 / "prepare.py")
    documents, partitions = load_corpus(args.corpus, settings)
    engine = SearchEngine(documents, partitions, lr6, settings,
                          read_json(args.corpus / "tfidf_train.json"))
    if args.command == "evaluate":
        queries, grades = load_queries(args.lr6, engine.positions, settings["paraphrases"])
        evaluated = evaluate(engine, queries, grades, settings)
        result = save_results(args.out, evaluated, settings, digest(settings_path), lr6, len(engine.ids))
    else:
        result = engine.search(args.query)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
