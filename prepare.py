"""Load NASA C-MAPSS FD001, compute remaining useful life (RUL), build features and labels."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
SUBSET = "FD001"
HORIZON = 30  # predict failure within this many cycles
WINDOWS = (5, 10, 20)

COLUMNS = (["engine", "cycle", "setting1", "setting2", "setting3"]
           + [f"s{i}" for i in range(1, 22)])


def read(name):
    df = pd.read_csv(DATA_DIR / f"{name}_{SUBSET}.txt", sep=r"\s+", header=None)
    df.columns = COLUMNS
    return df


def load():
    train, test = read("train"), read("test")
    # Train engines run until failure: RUL = last cycle - current cycle
    train["rul"] = train.groupby("engine")["cycle"].transform("max") - train["cycle"]
    # Test engines stop early; RUL_FD001.txt gives the true RUL at each engine's last cycle
    true_rul = pd.read_csv(DATA_DIR / f"RUL_{SUBSET}.txt", header=None)[0]
    last = test.groupby("engine")["cycle"].transform("max")
    test["rul"] = last - test["cycle"] + test["engine"].map(dict(enumerate(true_rul, start=1)))
    return train, test


def useful_sensors(train, min_std=0.01):
    """Drop sensors that barely change in training data: they carry no information."""
    sensors = [c for c in COLUMNS if c.startswith("s") and not c.startswith("setting")]
    return [s for s in sensors if train[s].std() > min_std]


def add_features(df, sensors):
    """Rolling statistics per engine. Each row only uses its own engine's past cycles,
    so no information leaks from the future or from other engines."""
    df = df.sort_values(["engine", "cycle"]).copy()
    g = df.groupby("engine")
    new = {}
    for s in sensors:
        for w in WINDOWS:
            new[f"{s}_mean{w}"] = g[s].transform(lambda x: x.rolling(w, min_periods=1).mean())
            new[f"{s}_std{w}"] = g[s].transform(lambda x: x.rolling(w, min_periods=2).std()).fillna(0)
        # trend: change in the 10-cycle average over the last 10 cycles
        new[f"{s}_trend10"] = (new[f"{s}_mean10"] - new[f"{s}_mean10"].groupby(df["engine"]).shift(10)).fillna(0)
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    df["label"] = (df["rul"] <= HORIZON).astype(int)
    return df


def feature_columns(df, sensors):
    return ["cycle"] + sensors + [c for c in df.columns if any(c.startswith(s + "_") for s in sensors)]


if __name__ == "__main__":
    train, test = load()
    sensors = useful_sensors(train)
    print(f"Train: {train['engine'].nunique()} engines, {len(train):,} rows | "
          f"Test: {test['engine'].nunique()} engines, {len(test):,} rows")
    print(f"Engine lifetimes (cycles): min {train.groupby('engine')['cycle'].max().min()}, "
          f"median {train.groupby('engine')['cycle'].max().median():.0f}, "
          f"max {train.groupby('engine')['cycle'].max().max()}")
    dropped = [c for c in COLUMNS if c.startswith("s") and not c.startswith("setting") and c not in sensors]
    print(f"Kept {len(sensors)} sensors, dropped {len(dropped)} flat ones: {dropped}")

    train_f, test_f = add_features(train, sensors), add_features(test, sensors)
    feats = feature_columns(train_f, sensors)
    print(f"Features per row: {len(feats)}")
    print(f"Label = fails within {HORIZON} cycles | positive rate: train {train_f['label'].mean():.1%}, "
          f"test {test_f['label'].mean():.1%}")
    train_f.to_parquet("train_features.parquet")
    test_f.to_parquet("test_features.parquet")
    print("Saved train_features.parquet and test_features.parquet")
