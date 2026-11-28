"""Audit pilot labels against documented evidence and generate the review packet."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from prepare import write_csv, write_json

LABELS = ("0", "1", "2", "3", "NA")
GUIDELINE_VERSION = "1.0"
INITIAL_SHA256 = "41cf4e2fd078b90626e1f4eb7327a27969f2b8a65e12302137931feeee49e9b6"


def read_index(path, key):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {row[key]: row for row in rows}
    if len(index) != len(rows) or "" in index:
        raise ValueError(f"Неуникальные или пустые ключи в {path.name}")
    return index


def rubric_label(evidence):
    decision = (evidence["interpretable"], evidence["match"], evidence["context"])
    choices = {
        ("no", "unknown", "no"): "NA",
        ("yes", "none", "no"): "0",
        ("yes", "adjacent", "no"): "1",
        ("yes", "core", "no"): "2",
        ("yes", "core", "yes"): "3",
    }
    if decision not in choices:
        raise ValueError(f"Несовместимые признаки в паре {evidence['pair_id']}")
    return choices[decision]


def audit(inputs, corpus, output):
    initial_path = inputs / "annotations_initial.csv"
    if sha256(initial_path.read_bytes()).hexdigest() != INITIAL_SHA256:
        raise ValueError("Файл первичных оценок отличается от зафиксированной версии.")
    initial = read_index(initial_path, "pair_id")
    evidence = read_index(inputs / "annotation_evidence.csv", "pair_id")
    queries = read_index(inputs / "queries.csv", "query_id")
    clean = read_index(corpus / "clean.csv", "document_id")
    split = read_index(corpus / "split.csv", "document_id")
    corpus_manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    if not initial or initial.keys() != evidence.keys():
        raise ValueError("Пилот и проверка должны покрывать одни и те же пары.")

    pair_keys, reviewed, discrepancies, blind = set(), [], [], []
    original_counts, final_counts, query_counts = Counter(), Counter(), Counter()
    for pair_id, row in initial.items():
        query_id, doc_id, original = row["query_id"], row["document_id"], row["initial_label"]
        if (query_id, doc_id) in pair_keys or original not in LABELS:
            raise ValueError(f"Некорректная исходная запись для {pair_id}")
        if query_id not in queries or doc_id not in clean or doc_id not in split:
            raise ValueError(f"Пара {pair_id} ссылается на отсутствующий документ или запрос.")
        if split[doc_id]["partition"] != "validation":
            raise ValueError(f"Пилотная пара {pair_id} должна брать документ из validation.")
        pair_keys.add((query_id, doc_id))
        reason = evidence[pair_id]["evidence"].strip()
        if not reason:
            raise ValueError(f"Для пары {pair_id} требуется обоснование проверки.")
        final = rubric_label(evidence[pair_id])
        reviewed.append((pair_id, query_id, doc_id, final, GUIDELINE_VERSION, reason))
        if final != original:
            discrepancies.append((pair_id, original, row["rationale"], final, final, reason,
                                  GUIDELINE_VERSION))
        query = queries[query_id]
        blind.append((pair_id, query_id, query["query"], query["core"], query["context"],
                      query["adjacent"], clean[doc_id]["description"], "", "", ""))
        original_counts[original] += 1
        final_counts[final] += 1
        query_counts[query_id] += 1

    summary = {
        "data_version": corpus_manifest["version"],
        "guideline_version": GUIDELINE_VERSION,
        "initial_sha256": INITIAL_SHA256,
        "independent_human_review": False,
        "method": "single assistant pass and rule audit of separately recorded evidence",
        "split": "validation",
        "pairs": len(reviewed),
        "queries": dict(query_counts),
        "initial": {label: original_counts[label] for label in LABELS},
        "final": {label: final_counts[label] for label in LABELS},
        "same": len(reviewed) - len(discrepancies),
        "different": len(discrepancies),
        "match_fraction": (len(reviewed) - len(discrepancies)) / len(reviewed),
        "human_cohen_kappa": None,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "annotations_final.csv",
              ("pair_id", "query_id", "document_id", "final_label", "guideline_version", "evidence"),
              reviewed)
    write_csv(output / "disagreements.csv",
              ("pair_id", "initial_label", "initial_rationale", "audit_label",
               "final_label", "reason", "guideline_version"), discrepancies)
    write_json(output / "pilot_summary.json", summary)
    write_csv(corpus / "review_packet.csv",
              ("pair_id", "query_id", "query", "core", "context", "adjacent", "description",
               "review_label", "review_confidence", "review_rationale"), blind)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(Path(__file__).resolve().parent, args.corpus, args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
