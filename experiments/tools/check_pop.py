"""Audit the fixed Top-K candidates and independently score train-only POP."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read_split(dataset, split):
    with (dataset / f"{split}.csv").open(encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src, delimiter="\t")


def evaluate(dataset):
    clicked = defaultdict(set)
    popularity = Counter()
    for split in ["train", "dev", "test"]:
        for row in read_split(dataset, split):
            uid, iid = int(row["user_id"]), int(row["item_id"])
            clicked[uid].add(iid)
            if split == "train":
                popularity[iid] += 1
    for split in ["dev", "test"]:
        totals = Counter()
        count = 0
        repeated_rows = 0
        known_positive_rows = 0
        target_in_negatives_rows = 0
        for row in read_split(dataset, split):
            uid, iid = int(row["user_id"]), int(row["item_id"])
            negatives = json.loads(row["neg_items"])
            if len(negatives) != 99:
                raise ValueError(f"Expected 99 negatives in {dataset.name}/{split}, user {uid}")
            repeated_rows += len(set(negatives)) != len(negatives)
            known_positive_rows += bool(clicked[uid].intersection(negatives))
            target_in_negatives_rows += iid in negatives
            # BaseRunner counts all score ties ahead of the positive.
            rank = 1 + sum(popularity[item] >= popularity[iid] for item in negatives)
            for k in (5, 10, 20):
                hit = rank <= k
                totals[f"HR@{k}"] += hit
                totals[f"NDCG@{k}"] += hit / math.log2(rank + 1)
            count += 1
        yield {"dataset": dataset.name, "split": split, "rows": count,
               "duplicate_negative_rows": repeated_rows,
               "known_positive_as_negative_rows": known_positive_rows,
               "target_as_negative_rows": target_in_negatives_rows,
               **{key: f"{value / count:.8f}" for key, value in totals.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = [record for dataset in args.datasets for record in evaluate(dataset)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    for record in results:
        print(record)
