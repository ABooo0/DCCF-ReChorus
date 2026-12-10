"""Generate nested 10%, 20% and 30% synthetic-click training sets for E7."""

import argparse
from collections import defaultdict
import csv
import filecmp
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src, delimiter="\t")


def generate(source, seed):
    original = list(read_rows(source / "train.csv"))
    if set(original[0]) != {"user_id", "item_id", "time"}:
        raise ValueError("Expected the unmodified Grocery training schema")
    eligible = sorted({int(row["item_id"]) for row in original})
    seen = defaultdict(set)
    for split in ("train", "dev", "test"):
        for row in read_rows(source / f"{split}.csv"):
            seen[int(row["user_id"])].add(int(row["item_id"]))
    rng = random.Random(seed)
    synthetic = []
    for percent in (10, 20, 30):
        goal = round(len(original) * percent / 100)
        while len(synthetic) < goal:
            anchor = rng.choice(original)
            uid, iid = int(anchor["user_id"]), rng.choice(eligible)
            if iid in seen[uid]:
                continue
            seen[uid].add(iid)
            synthetic.append({"user_id": uid, "item_id": iid, "time": anchor["time"]})
        output = source.parent / f"Grocery_noise{percent}"
        with TemporaryDirectory(dir=source.parent) as temp:
            stage = Path(temp) / output.name
            stage.mkdir()
            for name in ("dev.csv", "test.csv", "item_meta.csv"):
                shutil.copyfile(source / name, stage / name)
            with (stage / "train.csv").open("w", encoding="utf-8", newline="") as dest:
                writer = csv.DictWriter(dest, fieldnames=list(original[0]), delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(original)
                writer.writerows(synthetic)
            if output.exists():
                for file in stage.iterdir():
                    if not filecmp.cmp(file, output / file.name, shallow=False):
                        raise ValueError(f"Existing dataset differs from this seed: {output}")
            else:
                stage.rename(output)
        print(output.name, len(original), "+", len(synthetic), "training interactions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[2] / "ReChorus/data/Grocery_and_Gourmet_Food"
    parser.add_argument("--source", type=Path, default=default)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(args.source, args.seed)
