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


def sampled_ranks(test, recommendations):
    for actual, rec in zip(test, records(recommendations), strict=True):
        uid, target = int(actual["user_id"]), int(actual["item_id"])
        ids = numbers(rec["rec_items"], int)
        scores = numbers(rec["rec_predictions"], float)
        if (int(rec["user_id"]) != uid or len(ids) != len(scores) or
                sorted(ids) != sorted([target] + json.loads(actual["neg_items"]))):
            raise ValueError(f"Incompatible test row for user {uid}")
        score = scores[ids == target][0]
        yield (scores >= score).sum()


def summarize_ranks(dataset, users, items, targets, ranks, *, crossed=False):
    head = set(sorted(items, key=lambda i: (-items[i], i))[:math.ceil(0.2 * len(items))])
    groups = {}
    for (uid, target), rank in zip(targets, ranks, strict=True):
        degree = users[uid]
        user_group = "users_1_3" if degree <= 3 else "users_4_9" if degree <= 9 else "users_10_plus"
        item_group = "items_head" if target in head else "items_tail"
        labels = ("all", user_group, item_group)
        if crossed:
            labels += (f"{user_group}_{item_group}",)
        for group in labels:
            totals = groups.setdefault(group, Counter())
            totals["rows"] += 1
            for k in (5, 10, 20):
                totals[f"HR@{k}"] += rank <= k
                totals[f"NDCG@{k}"] += (rank <= k) / math.log2(rank + 1)
    for group, totals in groups.items():
        yield {"dataset": dataset, "group": group, "rows": totals["rows"],
               **{k: f"{v/totals['rows']:.8f}" for k, v in totals.items() if k != "rows"}}


def evaluate(dataset, recommendations, *, crossed=False):
    users, items = Counter(), Counter()
    for row in records(dataset / "train.csv"):
        users[int(row["user_id"])] += 1
        items[int(row["item_id"])] += 1
    test = sorted(records(dataset / "test.csv"), key=lambda x: (int(x["user_id"]), float(x["time"])))
    targets = ((int(row["user_id"]), int(row["item_id"])) for row in test)
    yield from summarize_ranks(dataset.name, users, items, targets, sampled_ranks(test, recommendations), crossed=crossed)


def evaluate_full(dataset, log):
    import torch
    from full_rank import load_run
    from utils.catalogue import catalogue_ranks

    torch.set_num_threads(3)
    model, name, corpus = load_run(log, torch.device("cpu"))
    if corpus.dataset != dataset.name:
        raise ValueError(f"The checkpoint uses {corpus.dataset}, but the candidate file uses {dataset.name}")
    train = corpus.data_df["train"]
    test = corpus.data_df["test"]
    ranks = catalogue_ranks(model, name, corpus, "test", verify_scores=True)
    yield from summarize_ranks(corpus.dataset, Counter(train.user_id), Counter(train.item_id),
                               zip(test.user_id, test.item_id), ranks, crossed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("recommendations", type=Path, nargs="?")
    parser.add_argument("--log", type=Path, help="Include the matched checkpoint's full-catalogue and crossed groups")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    recommendations = args.recommendations
    if recommendations is None and args.log:
        model = args.log.stem.split("-", 1)[0]
        recommendations = args.log.with_suffix("") / f"rec-{model}-test.csv"
    if recommendations is None:
        parser.error("Provide the sampled recommendations or --log")
    rows = list(evaluate(args.dataset, recommendations, crossed=bool(args.log)))
    if args.log:
        rows = [{"protocol": "sampled", **row} for row in rows]
        rows.extend({"protocol": "full", **row} for row in evaluate_full(args.dataset, args.log))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(rows[0])
