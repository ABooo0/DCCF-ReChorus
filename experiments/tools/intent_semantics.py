"""Measure E9 alignment of item intents with the supplied category metadata."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import normalized_mutual_info_score

from full_rank import ROOT, load_run


def raw_genres(archive, dataset):
    mapping = json.loads((dataset / "item2newid.json").read_text(encoding="utf-8"))
    with ZipFile(archive) as movies:
        metadata = movies.read("ml-1m/movies.dat").decode("latin-1")
    labels = {}
    for line in metadata.splitlines():
        movie, _, genres = line.split("::")
        if movie in mapping:
            labels[mapping[movie]] = genres.split("|")
    return labels


def enrichment(assignments, labels, fields):
    # MovieLens movies can contribute to several genres. Each genre prevalence
    # uses the number of movies as its denominator.
    records = pd.DataFrame({"intent": assignments["intent"], "category": labels}).explode("category")
    counts = pd.crosstab(records["intent"], records["category"])
    cluster_sizes = assignments["intent"].value_counts()
    category_sizes = counts.sum(axis=0)
    for intent, row in counts.iterrows():
        size = int(cluster_sizes[intent])
        for category, count in row.items():
            prevalence = float(count / size)
            reference = float(category_sizes[category] / len(assignments))
            yield {**fields, "intent": int(intent), "category": category, "items_in_intent": size,
                   "items_with_category": int(count), "category_prevalence": prevalence,
                   "global_prevalence": reference, "enrichment": prevalence / reference}


def shuffled_alignment(intents, categories):
    rng = np.random.default_rng(0)
    _, intent_ids = np.unique(intents, return_inverse=True)
    _, category_ids = np.unique(categories, return_inverse=True)
    n_intents, n_categories = intent_ids.max() + 1, category_ids.max() + 1
    nmi, purity = [], []
    for _ in range(100):
        shuffled = rng.permutation(category_ids)
        nmi.append(normalized_mutual_info_score(shuffled, intent_ids, average_method="arithmetic"))
        cells = np.bincount(intent_ids * n_categories + shuffled, minlength=n_intents * n_categories)
        counts = cells.reshape(n_intents, n_categories)
        purity.append(counts.max(axis=1).sum() / len(intents))
    return {"shuffled_NMI_mean": float(np.mean(nmi)), "shuffled_purity_mean": float(np.mean(purity))}


@torch.no_grad()
def evaluate(log, archive):
    model, name, corpus = load_run(log, torch.device("cpu"), dev_only=True)
    if name not in ("DCCF", "TIDCCF"):
        raise ValueError(f"{name} has no item intent assignments")
    folder = ROOT / "ReChorus/data" / corpus.dataset
    labels = {"Grocery_and_Gourmet_Food": "i_category", "ML_1MTOPK": "i_genre_c"}
    category = labels[corpus.dataset]
    metadata = pd.read_csv(folder / "item_meta.csv", sep="\t", usecols=["item_id", category])
    train_items = corpus.data_df["train"]["item_id"].unique()
    items = metadata.loc[metadata.item_id.isin(train_items)].dropna().copy()
    if items.empty or items.item_id.duplicated().any():
        raise ValueError(f"Expected unique annotated training items in {folder / 'item_meta.csv'}")
    ids = torch.as_tensor(items.item_id.to_numpy().copy(), dtype=torch.long)
    probabilities = model.route_intent(model.item_embedding(ids), model.item_intent)
    items["intent"] = probabilities.argmax(dim=1).numpy()
    table = pd.crosstab(items["intent"], items[category])
    fields = {"dataset": corpus.dataset, "model": name, "stage": log.parent.name, "run": log.stem}
    counts = {"train_items": len(train_items), "annotated_items": len(items), "metadata_categories": table.shape[1],
              "prototypes": probabilities.shape[1], "assigned_intents": table.shape[0]}
    summary = {**fields, **counts,
               "NMI": normalized_mutual_info_score(items[category], items["intent"], average_method="arithmetic"),
               "purity": float(table.max(axis=1).sum() / len(items)),
               "dominant_category_share": float(table.sum(axis=0).max() / len(items)),
               **shuffled_alignment(items["intent"], items[category])}
    if corpus.dataset == "ML_1MTOPK":
        if archive is None:
            raise ValueError("Use --movielens-archive to join named genres using the source movie IDs")
        genre_by_item = raw_genres(archive, folder)
        long_labels = items.item_id.map(genre_by_item)
        if long_labels.isna().any():
            raise ValueError("Named genres do not cover all annotated items")
    else:
        long_labels = items[category].astype(int).astype(str)
    rows = list(enrichment(items, long_labels, fields))
    return summary, rows


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--movielens-archive", type=Path, help="Original ml-1m.zip for named genres")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/v2")
    args = parser.parse_args()
    torch.set_num_threads(2)
    summary, category_rows = [], []
    for log in args.logs:
        metrics, rows = evaluate(log, args.movielens_archive)
        summary.append(metrics)
        category_rows.extend(rows)
        print(metrics)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.output_dir / "intent_semantics.csv", summary)
    write_table(args.output_dir / "intent_category_enrichment.csv", category_rows)


if __name__ == "__main__":
    main()
