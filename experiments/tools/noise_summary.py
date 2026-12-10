"""Compare noisy Grocery runs to their clean, same-seed test baselines."""

import csv

from summarize_main import ROOT, eligible_runs, read_csv


def main():
    folder = ROOT / "results"
    clean = eligible_runs(folder)
    rows = []
    for run in read_csv(folder / "local_runs.csv"):
        if run["split"] != "test" or not run["dataset"].startswith("Grocery_noise"):
            continue
        model, seed = run["model"], int(run["seed"])
        baseline = clean.get(("Grocery_and_Gourmet_Food", model), {}).get(seed)
        if not baseline or run["stage"] != baseline["stage"].replace("E1", "E7", 1):
            continue
        initial, noisy = (float(row["NDCG@10"]) for row in (baseline, run))
        rows.append({"noise_percent": int(run["dataset"].removeprefix("Grocery_noise")),
                     "model": model, "seed": seed, "clean_NDCG@10": initial, "noisy_NDCG@10": noisy,
                     "relative_drop_percent": f"{100 * (initial - noisy) / initial:.3f}",
                     "clean_HR@10": baseline["HR@10"], "noisy_HR@10": run["HR@10"],
                     "device": run["device"], "stage": run["stage"]})
    if not rows:
        raise SystemExit("No completed noisy-data runs with a matched clean baseline")
    rows.sort(key=lambda r: (r["model"], r["seed"], r["noise_percent"]))
    with (folder / "noise_robustness.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Compared {len(rows)} noisy test runs with their clean baselines")


if __name__ == "__main__":
    main()
