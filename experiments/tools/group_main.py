"""Re-evaluate recommendation lists by user and item group for every eligible main run."""

import csv

from group_eval import evaluate
from summarize_main import ROOT, eligible_runs, METRICS


def main():
    folder = ROOT / "results"
    rows = []
    for (dataset, model), runs in sorted(eligible_runs(folder).items()):
        for seed, run in sorted(runs.items()):
            directory = (ROOT / run["log"]).with_suffix("")
            rec = directory / f"rec-{model}-test.csv"
            groups = list(evaluate(ROOT / "ReChorus/data" / dataset, rec))
            overall = next(row for row in groups if row["group"] == "all")
            for metric in METRICS:
                if abs(float(overall[metric]) - float(run[metric])) > 0.000051:
                    raise ValueError(f"{directory.name}: recomputed {metric} differs from the native log")
            rows.extend(dict(model=model, seed=seed, stage=run["stage"], **row) for row in groups)
    if not rows:
        raise SystemExit("No eligible recommendations")
    with (folder / "activity_popularity_groups.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {sum(row['group'] == 'all' for row in rows)} test recommendation lists")


if __name__ == "__main__":
    main()
