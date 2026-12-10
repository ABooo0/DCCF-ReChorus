"""Prepare ReChorus Top-K inputs from the official GroupLens ml-1m.zip."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def positive_core(ratings):
    rows = ratings.loc[ratings.rating >= 4].copy()
    while True:
        users = rows.groupby("uid").uid.transform("size") >= 5
        items = rows.groupby("iid").iid.transform("size") >= 5
        if (users & items).all():
            return rows
        rows = rows.loc[users & items].copy()


def sample_negatives(rows, items, clicked, seed):
    rng = np.random.RandomState(seed)
    draws = rng.choice(items, (len(rows), 99))
    for uid, candidates in zip(rows.user_id, draws):
        excluded = clicked[uid].copy()
        if len(items) - len(excluded) < len(candidates):
            raise ValueError(f"Too few negative candidates for user {uid}")
        for j, candidate in enumerate(candidates):
            while candidate in excluded:
                candidate = rng.choice(items)
            candidates[j] = candidate
            excluded.add(candidate)
    return draws.tolist()


def prepare(archive, output):
    with ZipFile(archive) as raw:
        with raw.open("ml-1m/ratings.dat") as stream:
            ratings = pd.read_csv(stream, sep="::", engine="python", header=None,
                                  names=["uid", "iid", "rating", "time"],
                                  dtype={"uid": str, "iid": str})
        with raw.open("ml-1m/movies.dat") as stream:
            movies = pd.read_csv(stream, sep="::", engine="python", header=None,
                                 names=["iid", "title", "genres"], dtype={"iid": str},
                                 encoding="latin-1")
    rows = positive_core(ratings)
    timestamp = pd.to_datetime(rows.time, unit="s", utc=True)
    # The source notebook uses the machine's local calendar. Fix it to UTC.
    # Its day zero is the first retained interaction, including low ratings.
    retained = ratings.uid.isin(rows.uid.unique()) & ratings.iid.isin(rows.iid.unique())
    start = pd.to_datetime(ratings.loc[retained, "time"].min(), unit="s", utc=True).normalize()
    rows["c_day_f"] = (timestamp.dt.normalize() - start).dt.days
    rows["c_hour_c"] = timestamp.dt.hour
    rows["c_weekday_c"] = timestamp.dt.weekday
    rows["c_period_c"] = np.take(
        [8,8,8,8,8,0,0,0,0,1,1,2,2,3,3,3,4,4,5,5,6,6,7,7], rows.c_hour_c
    )
    end = rows.c_day_f.max()
    train = rows.loc[rows.c_day_f <= int(end * 0.8)].copy()
    # Preserve source order at equal timestamps so each row receives the same
    # negative draws on NumPy 1.x and 2.x.
    future = rows.loc[rows.c_day_f > int(end * 0.8)].sort_values("time", kind="stable")
    future = future.loc[future.uid.isin(train.uid) & future.iid.isin(train.iid)]
    dev = future.loc[future.c_day_f <= int(end * 0.9)].copy()
    test = future.loc[future.c_day_f > int(end * 0.9)].copy()
    output.mkdir(parents=True, exist_ok=True)
    for raw_id, column, filename in [
        ("uid", "user_id", "user2newid"), ("iid", "item_id", "item2newid")
    ]:
        mapping = {v: i for i, v in enumerate(sorted(train[raw_id].unique()), 1)}
        (output / f"{filename}.json").write_text(json.dumps(mapping), encoding="utf-8")
        for frame in (train, dev, test):
            frame[column] = frame[raw_id].map(mapping)
    all_rows = pd.concat([train, dev, test])
    clicked = all_rows.groupby("user_id").item_id.agg(set).to_dict()
    items = all_rows.item_id.unique()
    dev["neg_items"] = sample_negatives(dev, items, clicked, 1)
    test["neg_items"] = sample_negatives(test, items, clicked, 2)
    cols = ["user_id", "item_id", "time", "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f"]
    for split, frame in [("train", train), ("dev", dev), ("test", test)]:
        frame.to_csv(output / f"{split}.csv", sep="\t", index=False, lineterminator="\n",
                     columns=cols if split == "train" else cols + ["neg_items"])
        print(split, len(frame), "rows,", frame.user_id.nunique(), "users,", frame.item_id.nunique(), "items")
    movie_ids = train.set_index("iid").item_id.to_dict()
    meta = movies[movies.iid.isin(movie_ids)].copy()
    meta["item_id"] = meta.iid.map(movie_ids)
    for field, column in [("title", "i_title_c"), ("genres", "i_genre_c")]:
        meta[column] = pd.factorize(meta[field], sort=True)[0] + 1
    meta.to_csv(output / "item_meta.csv", sep="\t", index=False, lineterminator="\n",
                columns=["item_id", "i_genre_c", "i_title_c"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "ML_1MTOPK")
    args = parser.parse_args()
    prepare(args.archive, args.output)
