"""Compute E6 test metrics by train user degree and train item popularity."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re

import numpy as np


def records(path):
    with path.open(encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src, delimiter="\t")


def numbers(text, dtype):
    # NumPy 2 repr includes explicit scalar constructors in upstream rec files.
    text = re.sub(r"np\.(?:int|float)\d+\(([-+.0-9eE]+)\)", r"\1", text)
    return np.fromstring(text.strip("[]"), sep=",", dtype=dtype)


def evaluate(dataset, recommendations):
    users, items = Counter(), Counter()
    for row in records(dataset / "train.csv"):
        users[int(row["user_id"])] += 1
        items[int(row["item_id"])] += 1
    head = set(sorted(items, key=lambda i: (-items[i], i))[:math.ceil(0.2 * len(items))])
    test = sorted(records(dataset / "test.csv"), key=lambda x: (int(x["user_id"]), float(x["time"])))
    groups = {}
    for actual, rec in zip(test, records(recommendations), strict=True):
        uid, target = int(actual["user_id"]), int(actual["item_id"])
        ids = numbers(rec["rec_items"], int)
        scores = numbers(rec["rec_predictions"], float)
        if (int(rec["user_id"]) != uid or len(ids) != len(scores) or
                sorted(ids) != sorted([target] + json.loads(actual["neg_items"]))):
            raise ValueError(f"Incompatible test row for user {uid}")
        score = scores[ids == target][0]
        rank = (scores >= score).sum()
        degree = users[uid]
        user_group = "users_1_3" if degree <= 3 else "users_4_9" if degree <= 9 else "users_10_plus"
        for group in ("all", user_group, "items_head" if target in head else "items_tail"):
            totals = groups.setdefault(group, Counter())
            totals["rows"] += 1
            for k in (5, 10, 20):
                totals[f"HR@{k}"] += rank <= k
                totals[f"NDCG@{k}"] += (rank <= k) / math.log2(rank + 1)
    for group, totals in groups.items():
        yield {"dataset": dataset.name, "group": group, "rows": totals["rows"],
               **{k: f"{v/totals['rows']:.8f}" for k, v in totals.items() if k != "rows"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("recommendations", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = list(evaluate(args.dataset, args.recommendations))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(rows[0])
