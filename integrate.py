"""Run python integrate.py to rebuild the player-by-horizon dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg

DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "processed"
LABELS = ["target_points", "target_known", "target_blank"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_points(history):
    # Only use match scores to check labels. A double GW can have two distinct fixtures.
    for season, part in history.groupby("season"):
        raw = pd.read_csv(DATA / "raw" / season / "gws/merged_gw.csv",
                          usecols=["GW", "element", "fixture", "total_points"]).drop_duplicates()
        check(not raw.duplicated(["element", "fixture"]).any(), f"Conflicting scores in {season}")
        scores = raw.groupby(["element", "GW"]).total_points.sum()
        actual = part.join(scores, on=["player_id", "target_gw"]).total_points
        check(actual.isna().eq(part.target_blank).all(), f"Unexpected absent results in {season}")
        check(actual.fillna(0).eq(part.target_points).all(), f"Target mismatch in {season}")


def build():
    players = pd.read_csv(OUT / "player_features.csv")
    history = pd.read_csv(OUT / "player_targets.csv.gz")
    live = pd.read_csv(OUT / "player_live.csv")
    context = pd.read_csv(OUT / "team_opponent_features.csv")
    check(history.target_known.all() and not history.split.eq("live").any(), "Unknown labels")
    check(live.split.eq("live").all() and not set(LABELS).intersection(live), "Unexpected live labels")
    check(not players.duplicated(cfg.PLAYER_KEYS).any(), "Duplicate player snapshot")
    for (season, gw), group in players.groupby(["season", "cutoff_gw"]):
        check(group.split.eq(cfg.get_split(season, gw)).all(), f"Wrong split {season} GW{gw}")
    verify_points(history)
    # Verify Constant's expanded copies agree with every original snapshot.
    snapshots = players.set_index(cfg.PLAYER_KEYS)
    for part in (history, live):
        expanded = part.set_index(cfg.PLAYER_KEYS)[snapshots.columns]
        pd.testing.assert_frame_equal(expanded, snapshots.reindex(expanded.index), check_dtype=False)
    keys = cfg.FINAL_KEYS + ["target_gw"]
    labels = pd.concat([history[keys + LABELS], live[keys]], ignore_index=True)
    check(not labels.duplicated(cfg.FINAL_KEYS).any(), "Duplicate player forecast")
    check(labels.horizon.isin(range(1, cfg.HORIZON + 1)).all() and
          labels.target_gw.eq(labels.cutoff_gw + labels.horizon).all(), "Invalid target week")
    check(labels.groupby(cfg.PLAYER_KEYS).size().eq(cfg.HORIZON).all(), "Missing horizons")
    rows = labels.merge(players, on=cfg.PLAYER_KEYS, how="left", validate="many_to_one")
    check(len(rows) == len(players) * cfg.HORIZON, "Missing player snapshots")
    check(not context.duplicated(cfg.OPPONENT_KEYS).any(), "Duplicate team horizons")
    result = rows.merge(context, on=cfg.OPPONENT_KEYS + ["target_gw"], how="left",
                        validate="many_to_one")
    inputs = result.drop(columns=LABELS)
    check(not inputs.isna().any().any(), "Missing input or unmatched key")
    check(np.isfinite(inputs.select_dtypes("number")).all().all(), "Nonfinite feature")
    check(result.loc[result.split.eq("live"), LABELS].isna().all().all(), "Live label leakage")
    # Transfers may change the player's team after the prediction was made.
    print("Blank flag differences:", int((history.target_blank.to_numpy() !=
          result.is_blank.iloc[:len(history)].to_numpy()).sum()))
    print(result.groupby("split").size())
    return result[list(inputs) + LABELS]


if __name__ == "__main__":
    frame = build()
    frame.to_csv(OUT / "final_dataset.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    print("Saved final_dataset.csv.gz", frame.shape)

