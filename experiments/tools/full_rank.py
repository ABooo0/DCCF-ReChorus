"""Evaluate a saved ReChorus checkpoint against every eligible catalog item."""

import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ReChorus/src"))
from helpers.BaseReader import BaseReader


def load_run(log_path, device, *, dev_only=False):
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if not lines or " END: " not in lines[-1]:
        raise ValueError("The training log is incomplete")
    model_name = re.search(r"Namespace\(model_name='(\w+)'", text)[1]
    params = dict(re.findall(r"^ (\w+)[ \t]+\|[ \t]*([^\r\n]*)", text, re.MULTILINE))
    # Upstream truncates long values in the argument table. The reader logs the full dataset name.
    corpus_entry = re.search(r'(?:Load|Save) corpus (?:from|to) [^\r\n]*[/\\]([^/\\\r\n]+)[/\\]BaseReader[^/\\\r\n]*\.pkl', text)
    if corpus_entry:
        params["dataset"] = corpus_entry[1]
    cls = getattr(import_module(f"models.general.{model_name}"), model_name)
    parser = cls.parse_model_args(BaseReader.parse_data_args(argparse.ArgumentParser()))
    manifest = log_path.with_suffix(".args.json")
    if manifest.is_file():
        args, _ = parser.parse_known_args(json.loads(manifest.read_text(encoding="utf-8")))
    else:
        args = parser.parse_args([v for key, value in params.items() if "--" + key in parser._option_string_actions
                                  for v in ("--" + key, value.strip())])
    args.path = str(ROOT / "ReChorus/data")
    args.device = device
    args.dev_only = dev_only or params.get("dev_only", "").strip() == "True"
    if model_name == "TIDCCF" and "intent_routing" not in params:
        args.intent_routing = "dot"
    corpus = BaseReader(args)
    model = cls(args, corpus).to(device)
    if model_name != "POP":
        checkpoint = ROOT / "ReChorus/model" / log_path.parent.name / (log_path.stem + ".pt")
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval(), model_name, corpus


def embedding_pairs(model, name):
    if name in ("DCCF", "TIDCCF"):
        return [model.propagate()[0].split((model.user_num, model.item_num))]
    if name == "LightGCN":
        users = torch.arange(model.user_num, device=model.device)
        items = torch.arange(model.item_num, device=model.device)
        return [model.encoder(users, items)]
    if name == "BUIR":
        u, i = model.user_online.weight, model.item_online.weight
        return [(model.predictor(u), i), (u, model.predictor(i))]
    if name == "POP":
        return [(torch.ones((model.user_num, 1), device=model.device, dtype=torch.float64),
                 torch.as_tensor(model.popularity, device=model.device)[:, None])]
    if name in ("BPRMF", "DirectAU"):
        return [(model.u_embeddings.weight, model.i_embeddings.weight)]
    raise ValueError(f"Unsupported model {name}")


@torch.no_grad()
def evaluate(log_path, device, *, dev_only=False):
    model, name, corpus = load_run(log_path, device, dev_only=dev_only)
    pairs = embedding_pairs(model, name)
    splits = ("dev", "test") if "test" in corpus.data_df else ("dev",)
    for split in splits:
        frame = corpus.data_df[split]
        ranks = []
        for start in range(0, len(frame), 128):
            batch = frame.iloc[start:start + 128]
            uids = batch.user_id.to_numpy().copy()
            users = torch.tensor(uids, dtype=torch.long, device=device)
            targets = torch.tensor(batch.item_id.to_numpy().copy(), dtype=torch.long, device=device)
            scores = sum(u[users] @ i.T for u, i in pairs)
            threshold = scores.gather(1, targets[:, None])
            if start == 0:
                candidates = torch.stack((targets, (targets % (model.item_num - 1)) + 1), dim=1)
                native = model({"user_id": users, "item_id": candidates,
                                "phase": split, "batch_size": len(batch)})["prediction"]
                torch.testing.assert_close(scores.gather(1, candidates), native, rtol=1e-4, atol=2e-5)
            scores[:, 0] = -torch.inf
            row_idx, col_idx = [], []
            for row, uid in enumerate(uids):
                seen = corpus.train_clicked_set[uid] | corpus.residual_clicked_set[uid]
                row_idx.extend([row] * len(seen))
                col_idx.extend(seen)
            scores[row_idx, col_idx] = -torch.inf
            # ReChorus puts the held-out item in a separate first column and
            # masks all known positives, including its catalog copy.
            ranks.extend((1 + (scores >= threshold).sum(1)).cpu().tolist())
        rank = np.array(ranks)
        row = {"run": log_path.stem, "stage": log_path.parent.name, "split": split, "rows": len(rank)}
        for k in (5, 10, 20):
            hit = rank <= k
            row[f"HR@{k}"] = f"{hit.mean():.8f}"
            row[f"NDCG@{k}"] = f"{(hit/np.log2(rank+1)).mean():.8f}"
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dev-only", action="store_true", help="Read train/dev only and evaluate dev")
    args = parser.parse_args()
    torch.set_num_threads(3)
    rows = [row for log in args.log for row in evaluate(log, torch.device(args.device), dev_only=args.dev_only)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
