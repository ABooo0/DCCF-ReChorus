"""Evaluate a saved ReChorus checkpoint against every eligible catalog item."""

import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ReChorus/src"))
from helpers.BaseReader import BaseReader
from utils.catalogue import catalogue_ranks, metrics_from_ranks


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


@torch.no_grad()
def evaluate(log_path, device, *, dev_only=False):
    model, name, corpus = load_run(log_path, device, dev_only=dev_only)
    splits = ("dev", "test") if "test" in corpus.data_df else ("dev",)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    late_test = bool(re.search(r"^ test_final_only[ \t]+\|[ \t]*True[ \t]*$", text, re.MULTILINE))
    for split in splits:
        ranks = catalogue_ranks(model, name, corpus, split, verify_scores=True, dev_only_mask=late_test)
        metrics = metrics_from_ranks(ranks, (5, 10, 20), ("HR", "NDCG"))
        yield {"run": log_path.stem, "stage": log_path.parent.name, "split": split, "rows": len(ranks),
               **{key: f"{value:.8f}" for key, value in metrics.items()}}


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
