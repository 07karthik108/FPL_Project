"""Load FPL data and build match records and team features. Run with python team_features.py."""

from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

from config import (
    LIVE_CUTOFF, LIVE_SEASON, SEASONS, TEAM_KEYS, TOTAL_GAMEWEEKS,
    HORIZON, OPPONENT_KEYS, target_gameweeks, get_cutoffs, get_historical_window, historical_gameweeks,
)

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
BASE_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
REQUIRED_COLUMNS = {
    "fixtures.csv": {"id", "event", "kickoff_time", "finished", "team_h", "team_a",
                     "team_h_score", "team_a_score"},
    "teams.csv": {"id", "name", "code"},
}


def _read_csv(source, filename):
    frame = pd.read_csv(source)
    missing = REQUIRED_COLUMNS[filename] - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Invalid {filename}: {len(frame)} rows, missing {sorted(missing)}")
    if frame["id"].isna().any() or not frame["id"].is_unique:
        raise ValueError(f"Missing or duplicate IDs in {filename}")
    return frame


def download_data():
    """Fetch only missing files and check their format before saving."""
    for season in SEASONS:
        folder = RAW_DIR / season
        folder.mkdir(parents=True, exist_ok=True)
        for filename in REQUIRED_COLUMNS:
            path = folder / filename
            if path.exists():
                continue
            response = requests.get(f"{BASE_URL}/{season}/{filename}", timeout=30)
            response.raise_for_status()
            _read_csv(BytesIO(response.content), filename)
            with path.open("xb") as output:
                output.write(response.content)
            print(f"Downloaded {season}/{filename}")


def load_season_data(season):
    """Keep team and fixture IDs scoped to the season in which they occur."""
    folder = RAW_DIR / season
    fixtures = _read_csv(folder / "fixtures.csv", "fixtures.csv")
    teams = _read_csv(folder / "teams.csv", "teams.csv")
    for side in ("team_h", "team_a"):
        if not fixtures[side].isin(teams["id"]).all():
            raise ValueError(f"{season}: unknown or missing team ID in {side}")
    return fixtures.assign(season=season), teams.assign(season=season)


def completed_mask(fixtures):
    scored = fixtures[["team_h_score", "team_a_score"]].notna().all(axis=1)
    return fixtures["finished"].eq(True) & scored


def inspect_season(season, fixtures=None, teams=None):
    if fixtures is None or teams is None:
        fixtures, teams = load_season_data(season)
    complete = completed_mask(fixtures)
    print(f"\n{season}: {len(teams)} teams, {len(fixtures)} fixtures, "
          f"{complete.sum()} finished with scores")
    print("Fixture columns:", ", ".join(fixtures.columns))
    print("Team columns:", ", ".join(teams.columns))
    if len(teams) != 20 or len(fixtures) != 380:
        print("Warning: expected 20 teams and 380 fixtures.")

    cutoff = LIVE_CUTOFF if season == LIVE_SEASON else TOTAL_GAMEWEEKS
    weeks = fixtures["event"]
    pending = weeks.between(1, cutoff) & ~complete
    missing = sorted(set(range(1, cutoff + 1)) - set(weeks.dropna()))
    print(f"Through GW{cutoff}: {pending.sum()} incomplete fixtures.")
    if pending.any():
        print("Incomplete by GW:", weeks[pending].value_counts().sort_index().to_dict())
    if missing:
        print("Gameweeks absent from schedule:", missing)
    if weeks.isna().any():
        print(f"Fixtures without a gameweek: {weeks.isna().sum()}")
    if season == LIVE_SEASON and (pending.any() or missing):
        print(f"Live GW{cutoff} is not ready. Refresh fixtures before prediction.")


def build_team_matches(fixtures):
    """Represent each finished, scored fixture once for each team."""
    games = fixtures.loc[completed_mask(fixtures)].copy()
    if not games["event"].isin(range(1, TOTAL_GAMEWEEKS + 1)).all():
        raise ValueError("Completed fixture has a missing or invalid gameweek")
    games["kickoff_time"] = pd.to_datetime(games["kickoff_time"], utc=True)
    if games["kickoff_time"].isna().any() or games["team_h"].eq(games["team_a"]).any():
        raise ValueError("Completed fixture has no kickoff time or identical teams")

    sides = []
    for team, opponent in [("team_h", "team_a"), ("team_a", "team_h")]:
        sides.append(pd.DataFrame({
            "season": games["season"],
            "gameweek": games["event"].astype(int),
            "fixture_id": games["id"],
            "team_id": games[team],
            "opponent_id": games[opponent],
            "kickoff_time": games["kickoff_time"],
            "is_home": int(team == "team_h"),
            "goals_scored": games[team + "_score"].astype(int),
            "goals_conceded": games[opponent + "_score"].astype(int),
        }))

    matches = pd.concat(sides, ignore_index=True)
    difference = matches["goals_scored"] - matches["goals_conceded"]
    matches["goal_difference"] = difference
    matches["league_points"] = 3 * difference.gt(0).astype(int) + difference.eq(0).astype(int)
    matches["win"] = difference.gt(0).astype(int)
    matches["draw"] = difference.eq(0).astype(int)
    matches["loss"] = difference.lt(0).astype(int)
    matches["clean_sheet"] = matches["goals_conceded"].eq(0).astype(int)
    matches["scored"] = matches["goals_scored"].gt(0).astype(int)
    return matches.sort_values(
        ["kickoff_time", "fixture_id", "is_home"], ascending=[True, True, False]
    ).reset_index(drop=True)


def summarize_window(window, team_ids):
    """Average over matches played. Leave averages undefined for empty groups."""
    stats = window.groupby("team_id").agg(
        avg_goals_scored=("goals_scored", "mean"),
        scoring_rate=("scored", "mean"),
        total_goals_scored=("goals_scored", "sum"),
        avg_goals_conceded=("goals_conceded", "mean"),
        clean_sheet_rate=("clean_sheet", "mean"),
        total_goals_conceded=("goals_conceded", "sum"),
        points_per_game=("league_points", "mean"),
        win_rate=("win", "mean"),
        draw_rate=("draw", "mean"),
        loss_rate=("loss", "mean"),
        avg_goal_difference=("goal_difference", "mean"),
        matches_played=("fixture_id", "size"),
    ).reindex(pd.Index(team_ids, name="team_id"))

    for venue, home in [("home", 1), ("away", 0)]:
        rows = window.loc[window["is_home"] == home]
        means = rows.groupby("team_id")[["goals_scored", "goals_conceded"]].mean()
        stats = stats.join(means.add_prefix(f"{venue}_avg_"))

    counts = ["matches_played", "total_goals_scored", "total_goals_conceded"]
    stats[counts] = stats[counts].fillna(0).astype(int)
    return stats.reset_index()


ELO_INITIAL = 1500.0
ELO_K = 20.0


def elo_by_gameweek(matches, teams, ratings):
    """Update the cross-season ratings by club code and snapshot by seasonal ID."""
    if teams["code"].isna().any() or not teams["code"].is_unique:
        raise ValueError("Elo requires a unique club code for each team")
    codes = teams.set_index("id")["code"].to_dict()
    for code in codes.values():
        ratings.setdefault(code, ELO_INITIAL)

    # The home row contains both scores. Using both rows would count games twice.
    home_rows = matches.loc[matches["is_home"] == 1].sort_values(
        ["kickoff_time", "fixture_id"]
    )
    if not home_rows["gameweek"].is_monotonic_increasing:
        raise ValueError("Overlapping gameweeks require deadline-based Elo snapshots")

    snapshots = {}
    for week in range(1, TOTAL_GAMEWEEKS + 1):
        games = home_rows.loc[home_rows["gameweek"] == week]
        for game in games.itertuples(index=False):
            home = codes[game.team_id]
            away = codes[game.opponent_id]
            expected = 1 / (1 + 10 ** ((ratings[away] - ratings[home]) / 400))
            actual = game.win + 0.5 * game.draw
            change = ELO_K * (actual - expected)
            ratings[home] += change
            ratings[away] -= change

        # Copy the values so later results cannot change earlier cutoffs.
        snapshots[week] = {team: ratings[code] for team, code in codes.items()}
    return snapshots


def build_team_features(season, fixtures, teams, matches, ratings=None):
    """Construct one row per team and eligible cutoff for a single season."""
    elo = elo_by_gameweek(matches, teams, {} if ratings is None else ratings)
    frames = []
    complete = completed_mask(fixtures)
    weeks = fixtures["event"]
    kickoff = pd.to_datetime(fixtures["kickoff_time"], utc=True)
    for split in ("train", "validation", "test", "live"):
        for cutoff in get_cutoffs(season, split):
            history = weeks.isin(historical_gameweeks(cutoff))
            # Blank weeks have no scheduled games. Pending games are different.
            pending = (history & ~complete).any()
            if split == "live":
                pending = pending or not (weeks.eq(cutoff) & complete).any()
            if pending:
                print(f"Skipping {season} GW{cutoff}: incomplete results")
                continue

            window = get_historical_window(matches, season, cutoff)
            if len(window) != 2 * history.sum():
                raise ValueError(f"{season} GW{cutoff}: inconsistent match count")
            # Kickoffs can detect overlapping schedules, not exact FPL deadlines.
            first_future = kickoff[weeks > cutoff].min()
            if window["kickoff_time"].ge(first_future).any():
                raise ValueError(f"{season} GW{cutoff}: overlapping gameweeks")

            stats = summarize_window(window, teams["id"])
            stats["elo_rating"] = stats["team_id"].map(elo[cutoff])
            stats.insert(0, "cutoff_gw", cutoff)
            stats.insert(0, "season", season)
            frames.append(stats)
    return frames



def build_opponent_features(features, fixtures):
    """Use the supplied schedule and only ratings/form from the forecast cutoff.

    Historical fixture files reflect final assignments, including rescheduling.
    They cannot reconstruct what was scheduled at each historical deadline.
    """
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



if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    download_data()
    seasons = []
    schedules = []
    feature_frames = []
    ratings = {}
    for season in sorted(SEASONS):
        fixtures, teams = load_season_data(season)
        inspect_season(season, fixtures, teams)
        matches = build_team_matches(fixtures)
        seasons.append(matches)
        schedules.append(fixtures[["season", "event", "team_h", "team_a"]])
        feature_frames.extend(build_team_features(season, fixtures, teams, matches, ratings))

    team_matches = pd.concat(seasons, ignore_index=True)
    output = PROCESSED_DIR / "team_matches.csv"
    team_matches.to_csv(output, index=False)
    print(f"Saved {len(team_matches)} team observations to {output}")

    features = pd.concat(feature_frames, ignore_index=True)
    if features.duplicated(TEAM_KEYS).any():
        raise ValueError("Duplicate team feature keys")
    output = PROCESSED_DIR / "team_features.csv"
    features.sort_values(TEAM_KEYS).to_csv(output, index=False)
    print(f"Saved {len(features)} team feature rows to {output}")

    opponents = build_opponent_features(features, pd.concat(schedules, ignore_index=True))
    output = PROCESSED_DIR / "opponent_features.csv"
    opponents.to_csv(output, index=False)
    print(f"Saved {len(opponents)} opponent feature rows to {output}")
