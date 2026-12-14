"""Build opponent_features.csv from the shared team snapshots and fixture schedules."""
from pathlib import Path

import numpy as np
import pandas as pd

from config import (HORIZON, OPPONENT_KEYS, SEASONS, TEAM_KEYS, TOTAL_GAMEWEEKS,
                    get_split, target_gameweeks)

DATA = Path(__file__).resolve().parent / "data"


def build_opponent_features(features, fixtures):
    """Use the supplied schedule and only ratings/form from the forecast cutoff.

    Historical fixture files reflect final assignments, including rescheduling.
    They cannot reconstruct what was scheduled at each historical deadline.
    """
    if features.duplicated(TEAM_KEYS).any() or features[TEAM_KEYS].isna().any().any():
        raise ValueError("Expected unique, complete team keys")
    for season, cutoff in features.groupby(["season", "cutoff_gw"]).groups:
        if get_split(season, cutoff) is None:
            raise ValueError(f"Invalid cutoff: {season} GW{cutoff}")
    if fixtures[["season", "event", "team_h", "team_a"]].isna().any().any():
        raise ValueError("Missing schedule information cannot be treated as a blank")
    targets = pd.DataFrame(
        [(cutoff, h, gw) for cutoff in features["cutoff_gw"].unique()
         for h, gw in enumerate(target_gameweeks(cutoff), start=1)],
        columns=["cutoff_gw", "horizon", "target_gw"],
    )
    grid = features[TEAM_KEYS + ["elo_rating"]].merge(targets, on="cutoff_gw")
    # Future scores, completion flags and difficulty ratings are never joined.
    sides = []
    for team, other in [("team_h", "team_a"), ("team_a", "team_h")]:
        side = fixtures[["season", "event", team, other]].rename(columns={
            "event": "target_gw", team: "team_id", other: "opponent_id",
        })
        sides.append(side.assign(home=int(team == "team_h")))
    games = grid.merge(pd.concat(sides), how="left", on=["season", "target_gw", "team_id"])

    metrics = [
        "elo_rating", "points_per_game", "avg_goals_scored", "avg_goals_conceded",
        "avg_goal_difference", "scoring_rate", "clean_sheet_rate", "win_rate",
    ]
    if not np.isfinite(features[metrics].to_numpy()).all():
        raise ValueError("Missing team performance cannot be treated as a blank")
    opponents = features[TEAM_KEYS + metrics].rename(columns={
        "team_id": "opponent_id", **{m: "opp_" + m for m in metrics},
    })
    games = games.merge(opponents, how="left", validate="many_to_one",
                        on=["season", "cutoff_gw", "opponent_id"])
    if (games["opponent_id"].notna() & games["opp_elo_rating"].isna()).any():
        raise ValueError("Scheduled opponent missing from cutoff features")

    # Equally weight each fixture. Blank weeks keep null averages and zero counts.
    games["elo_difference"] = games["elo_rating"] - games["opp_elo_rating"]
    averages = ["opp_" + m for m in metrics] + ["elo_difference"]
    result = games.groupby(OPPONENT_KEYS, as_index=False).agg(
        target_gw=("target_gw", "first"),
        fixture_count=("opponent_id", "count"),
        home_count=("home", "sum"),
        **{name: (name, "mean") for name in averages},
    )
    result["home_count"] = result["home_count"].astype(int)
    result["away_count"] = result["fixture_count"] - result["home_count"]
    result["is_blank"] = result["fixture_count"].eq(0).astype(int)
    if len(result) != len(features) * HORIZON or result.duplicated(OPPONENT_KEYS).any():
        raise ValueError("Expected one opponent row per team, cutoff and horizon")
    return result


def load_inputs():
    """Check full season coverage before interpreting absent fixtures as blanks."""
    teams = pd.read_csv(DATA / "processed/team_features.csv", float_precision="round_trip")
    expected = set()
    schedules = []
    for season in SEASONS:
        games = pd.read_csv(DATA / "raw" / season / "fixtures.csv",
                            usecols=["event", "team_h", "team_a"])
        ids = set(teams.loc[teams.season == season, "team_id"])
        pairs = {(a, b) for a in ids for b in ids if a != b}
        if (len(ids) != 20 or len(games) != len(pairs)
                or set(zip(games.team_h, games.team_a)) != pairs
                or not games.event.isin(range(1, TOTAL_GAMEWEEKS + 1)).all()):
            raise ValueError(f"{season}: incomplete schedule or mismatched team IDs")
        schedules.append(games.assign(season=season))
        for gw in range(1, TOTAL_GAMEWEEKS + 1):
            if get_split(season, gw):
                expected.update((season, gw, team) for team in ids)
    if set(teams[TEAM_KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError("Team snapshots do not match configured seasons and cutoffs")
    return teams, pd.concat(schedules, ignore_index=True)


def main():
    teams, schedule = load_inputs()
    result = build_opponent_features(teams, schedule)
    output = DATA / "processed/opponent_features.csv"
    result.to_csv(output, index=False)
    print(f"Saved {len(result)} rows to {output}")
    print(result.fixture_count.value_counts().sort_index())


if __name__ == "__main__":
    main()
