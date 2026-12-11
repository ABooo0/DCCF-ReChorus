"""Measure sampled scoring with one propagation per pass or per batch."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from full_rank import load_run
from utils.utils import batch_to_gpu


@torch.no_grad()
def measure(log, device, batch_size, repeats, split="test"):
    model, name, corpus = load_run(log, device, dev_only=split == "dev")
    if name not in ("DCCF", "TIDCCF"):
        raise ValueError(f"The {name} model does not use the DCCF propagation cache")
    data = model.Dataset(model, corpus, split)
    data.prepare()
    batches = [batch_to_gpu(batch, device) for batch in DataLoader(
        data, batch_size=batch_size, shuffle=False, collate_fn=data.collate_batch)]

    def predict(cached):
        model.cached_embeddings = None
        scores = []
        for batch in batches:
            if not cached:
                model.cached_embeddings = None
            scores.append(model(batch)["prediction"])
        return torch.cat(scores)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    model(batches[0])
    times = {True: [], False: []}
    reference = None
    for repeat in range(repeats):
        for cached in ((True, False) if repeat % 2 == 0 else (False, True)):
            sync()
            start = perf_counter()
            scores = predict(cached)
            sync()
            times[cached].append(perf_counter() - start)
            if reference is None:
                reference = scores
            else:
                torch.testing.assert_close(reference, scores, rtol=1e-5, atol=1e-6)
    cached, uncached = (median(times[mode]) for mode in (True, False))
    result = {"dataset": corpus.dataset, "model": name, "run": log.stem, "device": device.type,
              "threads": torch.get_num_threads(), "rows": len(data), "batches": len(batches),
              "batch_size": batch_size, "repeats": repeats, "cached_median_s": f"{cached:.4f}",
              "uncached_median_s": f"{uncached:.4f}", "speedup": f"{uncached/cached:.3f}"}
    if split == "dev":
        result["split"] = split
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.threads, args.batch_size) < 1:
        parser.error("Repeats, threads and batch size must be positive")
    torch.set_num_threads(args.threads)
    rows = []
    for log in args.logs:
        row = measure(log, torch.device(args.device), args.batch_size, args.repeats, split=args.split)
        rows.append(row)
        print(row, flush=True)
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
