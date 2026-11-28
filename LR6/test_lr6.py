import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from check_pilot import audit, read_index, rubric_label
from prepare import (PARTITIONS, Proposal, assign_groups, connect_groups, fit_train_tfidf,
                     inspect_overlaps, run, select_documents)

ROOT = Path(__file__).resolve().parent
SOURCE_SHA256 = "178ea3c109d69fbb882a57b0e6add38bc485e9660e8bffc4999b167e44c36a03"


def proposal(row, number, text, *authors):
    digest = sha256(text.encode()).hexdigest() if text else ""
    return Proposal(row, number, text, digest, frozenset(("author", a) for a in authors), "")


def file_digests(directory):
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}


class PreparationTests(unittest.TestCase):
    def test_discarded_duplicate_version_can_bridge_coauthors(self):
        raw = [
            proposal(1, "A", "один", "альфа"),
            proposal(2, "A", "два", "бета"),
            proposal(3, "B", "три", "бета"),
            proposal(4, "C", "четыре", "гамма"),
            proposal(5, "D", "пять", "дельта"),
            proposal(6, "E", "четыре", "эпсилон"),
        ]
        clean, excluded = select_documents(raw)
        self.assertEqual([item.row for item in clean], [1, 3, 4, 5])
        self.assertEqual([row[2] for row in excluded], ["K00001", "K00004"])
        groups = connect_groups(raw)
        self.assertEqual(groups[1], groups[3])
        self.assertEqual(groups[4], groups[6])
        split = assign_groups(clean, groups)
        self.assertEqual(set(split.values()), set(PARTITIONS))
        for counts in inspect_overlaps(raw, groups, split).values():
            self.assertFalse(any(counts.values()))

    def test_idf_ignores_validation_and_test_with_fixed_split(self):
        documents = {"a": "труба деталь", "b": "труба сборка", "c": "деталь сборка",
                     "d": "труба", "e": "труба"}
        split = {"a": "train", "b": "train", "c": "train", "d": "validation", "e": "test"}
        baseline = fit_train_tfidf(documents, split)
        contaminated = fit_train_tfidf(
            {**documents, "d": "чужойтермин труба", "e": "чужойтермин труба"}, split
        )
        self.assertEqual(baseline.vocabulary_, contaminated.vocabulary_)
        np.testing.assert_array_equal(baseline.idf_, contaminated.idf_)
        self.assertNotIn("чужойтермин", contaminated.vocabulary_)
        np.testing.assert_array_equal(
            baseline.transform(["деталь сборка"]).toarray(),
            contaminated.transform(["деталь сборка"]).toarray(),
        )

    def test_rubric_all_five_decisions(self):
        for values, label in (
            (("no", "unknown", "no"), "NA"),
            (("yes", "none", "no"), "0"),
            (("yes", "adjacent", "no"), "1"),
            (("yes", "core", "no"), "2"),
            (("yes", "core", "yes"), "3"),
        ):
            evidence = dict(zip(("interpretable", "match", "context"), values))
            self.assertEqual(rubric_label(evidence), label)
        with self.assertRaises(ValueError):
            rubric_label({"pair_id": "P", "interpretable": "no", "match": "core", "context": "yes"})

    @unittest.skipUnless(os.environ.get("KAIZEN_CSV"), "укажите KAIZEN_CSV для проверки на реестре")
    def test_snapshot_rebuild_and_pilot(self):
        source = Path(os.environ["KAIZEN_CSV"])
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            corpus_a, corpus_b = base / "corpus_a", base / "corpus_b"
            audit_a, audit_b = base / "audit_a", base / "audit_b"
            stats = run(source, corpus_a, SOURCE_SHA256)
            run(source, corpus_b, SOURCE_SHA256)
            packaged = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(stats, packaged)
            summary = audit(ROOT, corpus_a, audit_a)
            audit(ROOT, corpus_b, audit_b)
            self.assertEqual(file_digests(corpus_a), file_digests(corpus_b))
            comparison = file_digests(ROOT / "results")
            comparison.pop("manifest.json")
            self.assertEqual(file_digests(audit_a), comparison)
            self.assertEqual(file_digests(audit_a), file_digests(audit_b))
            self.assertEqual((summary["pairs"], summary["different"]), (20, 6))
            self.assertFalse(summary["independent_human_review"])

            clean = read_index(corpus_a / "clean.csv", "document_id")
            split = read_index(corpus_a / "split.csv", "document_id")
            self.assertEqual(clean.keys(), split.keys())
            original = {key: row["description"] for key, row in clean.items()}
            assignments = {key: entry["partition"] for key, entry in split.items()}
            updated = {
                key: text if assignments[key] == "train" else "контрольныйтокенкс " + text
                for key, text in original.items()
            }
            train = fit_train_tfidf(original, assignments)
            changed_holdout = fit_train_tfidf(updated, assignments)
            self.assertEqual(train.vocabulary_, changed_holdout.vocabulary_)
            np.testing.assert_array_equal(train.idf_, changed_holdout.idf_)
            self.assertNotIn("контрольныйтокенкс", changed_holdout.vocabulary_)

            with (corpus_a / "review_packet.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 20)
            self.assertFalse(any(row["review_label"] for row in rows))
            self.assertNotIn("initial_label", rows[0])
            self.assertNotIn("final_label", rows[0])


if __name__ == "__main__":
    unittest.main()
