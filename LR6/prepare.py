"""Prepare the private Kaizen retrieval corpus from the LR5 registry snapshot."""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer

VERSION = "1.2"
PARTITIONS = ("train", "validation", "test")
TARGET_SHARES = (0.65, 0.175, 0.175)
REQUIRED_FIELDS = {"№ КП", "Описание", "Автор", "Таб номер авторов", "№ РГ/МГ"}
NO_NAME = {"unknown", "none", "nan", "не указан", "нет данных"}


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(text.split())


@dataclass(frozen=True)
class Proposal:
    row: int
    number: str
    description: str
    text_hash: str
    author_keys: frozenset
    workgroup: str

    @property
    def document_id(self):
        return f"K{self.row:05d}"

    def group_keys(self):
        keys = set(self.author_keys)
        if self.number:
            keys.add(("proposal", self.number))
        if self.text_hash:
            keys.add(("description", self.text_hash))
        return keys


def read_registry(source):
    proposals = []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Отсутствуют поля: {', '.join(sorted(missing))}")
        for index, record in enumerate(reader, 1):
            if None in record or any(value is None for value in record.values()):
                raise ValueError(f"Некорректное число колонок в записи {index}")
            number = re.sub(r"\s+", "", normalize(record["№ КП"]))
            description = normalize(record["Описание"])
            digest = sha256(description.encode()).hexdigest() if description else ""
            author_keys = set()
            for value in re.split(r"[,;\s]+", normalize(record["Таб номер авторов"])):
                if re.fullmatch(r"\d+(?:\.0+)?", value):
                    employee = value.split(".")[0].lstrip("0")
                    if employee:
                        author_keys.add(("employee", employee))
            author_text = re.sub(r"\([^)]*\)", "", normalize(record["Автор"]))
            for value in re.split(r"[,;]+", author_text):
                name = " ".join(re.findall(r"[^\W\d_]+", value))
                if name and name not in NO_NAME:
                    author_keys.add(("author", name))
            proposals.append(Proposal(index, number, description, digest,
                                      frozenset(author_keys), normalize(record["№ РГ/МГ"])))
    return proposals


def select_documents(proposals):
    clean, exclusions = [], []
    numbers, texts = {}, {}
    for item in proposals:
        retained = ""
        if not item.number:
            reason = "missing_proposal_id"
        elif item.number in numbers:
            reason = "duplicate_proposal_id_keep_first"
            retained = numbers[item.number]
        else:
            numbers[item.number] = item.document_id
            if not item.text_hash:
                reason = "missing_description"
            elif not item.author_keys:
                reason = "unidentified_author"
            elif item.text_hash in texts:
                reason = "duplicate_description_keep_first_eligible"
                retained = texts[item.text_hash]
            else:
                texts[item.text_hash] = item.document_id
                clean.append(item)
                continue
        exclusions.append((item.document_id, reason, retained))
    return clean, exclusions


def connect_groups(proposals):
    # The discarded versions can still connect two retained proposals.
    parent = {item.row: item.row for item in proposals}

    def root(row):
        while row != parent[row]:
            parent[row] = parent[parent[row]]
            row = parent[row]
        return row

    first_by_key = {}
    for item in proposals:
        for key in sorted(item.group_keys()):
            first = first_by_key.setdefault(key, item.row)
            left, right = sorted((root(item.row), root(first)))
            parent[right] = left
    return {item.row: root(item.row) for item in proposals}


def assign_groups(clean, groups):
    sizes = Counter(groups[item.row] for item in clean)
    if len(sizes) < len(PARTITIONS):
        raise ValueError("Для train, validation и test нужно минимум три независимые группы.")
    targets = dict(zip(PARTITIONS, (len(clean) * share for share in TARGET_SHARES)))
    totals = Counter()
    split = {}
    ordered = sorted(sizes, key=lambda group: (-sizes[group], group))
    for index, group in enumerate(ordered):
        remaining = len(ordered) - index
        empty = [part for part in PARTITIONS if totals[part] == 0]
        candidates = empty if remaining == len(empty) else PARTITIONS
        partition = max(candidates, key=lambda part: targets[part] - totals[part])
        split[group] = partition
        totals[partition] += sizes[group]
    return split


def inspect_overlaps(proposals, groups, split):
    across = {part: {} for part in PARTITIONS}
    for item in proposals:
        group = groups[item.row]
        if group not in split:
            continue
        keys = item.group_keys() | {("group", group), ("source_row", item.row)}
        if item.workgroup:
            keys.add(("workgroup", item.workgroup))
        for kind, key in keys:
            across[split[group]].setdefault(kind, set()).add(key)
    overlaps = {}
    for first, second in combinations(PARTITIONS, 2):
        overlaps[f"{first}/{second}"] = {
            kind: len(across[first].get(kind, set()) & across[second].get(kind, set()))
            for kind in ("group", "source_row", "proposal", "author", "employee",
                         "description", "workgroup")
        }
    return overlaps


def fit_train_tfidf(documents, partition_by_id):
    vectorizer = TfidfVectorizer(
        lowercase=False, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
        min_df=2, norm="l2", smooth_idf=True,
    )
    train_text = [
        text for document_id, text in documents.items()
        if partition_by_id[document_id] == "train"
    ]
    return vectorizer.fit(train_text)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(source, destination, expected_sha256=None):
    digest = sha256(source.read_bytes()).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"SHA-256 исходного файла отличается: {digest}")
    raw = read_registry(source)
    clean, exclusions = select_documents(raw)
    groups = connect_groups(raw)
    split = assign_groups(clean, groups)
    overlaps = inspect_overlaps(raw, groups, split)
    if any(count for pair in overlaps.values() for kind, count in pair.items()
           if kind != "workgroup"):
        raise ValueError("Разбиение содержит пересечение по ключам группировки.")
    documents = {item.document_id: item.description for item in clean}
    partition_by_id = {item.document_id: split[groups[item.row]] for item in clean}
    vectorizer = fit_train_tfidf(documents, partition_by_id)
    stats = {
        "version": VERSION,
        "source_sha256": digest,
        "raw": len(raw),
        "clean": len(clean),
        "exclusions": dict(sorted(Counter(reason for _, reason, _ in exclusions).items())),
        "partitions": {
            name: {
                "documents": sum(part == name for part in partition_by_id.values()),
                "groups": sum(part == name for part in split.values()),
            }
            for name in PARTITIONS
        },
        "overlaps": overlaps,
        "tfidf_features": len(vectorizer.vocabulary_),
    }

    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_csv(destination / "clean.csv", ("document_id", "description"), documents.items())
    write_csv(destination / "split.csv", ("document_id", "group_id", "partition"),
              ((item.document_id, f"G{groups[item.row]:05d}", partition_by_id[item.document_id])
               for item in clean))
    write_csv(destination / "exclusions.csv", ("document_id", "reason", "retained_id"), exclusions)
    write_json(destination / "tfidf_train.json", {
        "terms": vectorizer.get_feature_names_out().tolist(),
        "idf": vectorizer.idf_.tolist(),
    })
    write_json(destination / "manifest.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    stats = run(args.source, args.out, args.expected_sha256)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
