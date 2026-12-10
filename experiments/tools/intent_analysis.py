"""Measure prototype diversity and intent usage in trained DCCF/TIDCCF checkpoints."""

import argparse
import csv
from pathlib import Path

import torch
from torch.nn import functional as F

from full_rank import load_run


@torch.no_grad()
def analyze(log):
    model, name, corpus = load_run(log, torch.device("cpu"))
    if name not in ("DCCF", "TIDCCF"):
        raise ValueError(f"{name} has no intent prototypes")
    train = corpus.data_df["train"]
    for side, field, table, prototypes in [
        ("user", "user_id", model.user_embedding, model.user_intent),
        ("item", "item_id", model.item_embedding, model.item_intent)
    ]:
        ids = torch.tensor(train[field].unique(), dtype=torch.long)
        prototypes = prototypes.double()
        probs = (table(ids).double() @ prototypes).softmax(1)
        mean = probs.mean(0)
        entropy = -(mean * mean.clamp_min(1e-12).log()).sum()
        row_entropies = -(probs * probs.clamp_min(1e-12).log()).sum(1)
        unit = F.normalize(prototypes.T, dim=1)
        pairs = torch.triu_indices(len(unit), len(unit), offset=1)
        cosine = (unit @ unit.T)[pairs[0], pairs[1]]
        yield {"run": log.stem, "stage": log.parent.name, "side": side, "train_nodes": len(ids),
               "assignment_layer": 1, "mean_prototype_norm": float(prototypes.norm(dim=0).mean()),
               "mean_top_probability": float(probs.max(dim=1).values.mean()),
               "prototypes": len(mean), "effective_intents": float(entropy.exp()),
               "mean_assignment_entropy": float(row_entropies.mean()),
               "mean_pair_cosine": float(cosine.mean()) if len(cosine) else "",
               "max_pair_cosine": float(cosine.max()) if len(cosine) else ""}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = [row for path in args.logs for row in analyze(path)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
