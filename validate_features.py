"""Run python validate_features.py after opponent_features.py. No network required."""
from collections import defaultdict
from statistics import fmean

import numpy as np
import pandas as pd

import config as cfg
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
RAW_DIR, PROCESSED_DIR = DATA / "raw", DATA / "processed"
# Independent reference settings for the Elo replay.
ELO_INITIAL, ELO_K = 1500.0, 20.0

MATCH_KEYS = ["season", "fixture_id", "team_id"]
OPP_STATS = ["elo_rating", "points_per_game", "avg_goals_scored",
             "avg_goals_conceded", "avg_goal_difference", "scoring_rate",
             "clean_sheet_rate", "win_rate"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(actual, expected, keys):
    """Check the exact key set, schema, missingness and every numeric value."""
    def indexed(frame):
        require(not frame[keys].isna().any().any(), f"Missing keys: {keys}")
        return frame.set_index(keys, verify_integrity=True).sort_index().sort_index(axis=1)

    pd.testing.assert_frame_equal(indexed(actual), indexed(pd.DataFrame(expected)),
                                  check_dtype=False, rtol=1e-10, atol=1e-10)


def summarize(rows, rating):
    require(rows, "An entire team window has no matches")
    result = {"matches_played": len(rows), "elo_rating": rating}
    for metric in ("goals_scored", "goals_conceded"):
        total = sum(r[metric] for r in rows)
        result["total_" + metric] = total
        result["avg_" + metric] = total / len(rows)
        for venue, home in [("home", 1), ("away", 0)]:
            scores = [r[metric] for r in rows if r["is_home"] == home]
            result[venue + "_avg_" + metric] = fmean(scores) if scores else np.nan
    for source, name in [("league_points", "points_per_game"), ("scored", "scoring_rate"),
                         ("goal_difference", "avg_goal_difference"),
                         *[(m, m + "_rate") for m in ("clean_sheet", "win", "draw", "loss")]]:
        result[name] = fmean(r[source] for r in rows)
    return result


def replay():
    """Independently reconstruct features from raw results, one week at a time."""
    ratings = defaultdict(lambda: ELO_INITIAL)
    matches, teams, opponents = [], [], []
    for season in sorted(cfg.SEASONS):
        folder = RAW_DIR / season
        clubs = pd.read_csv(folder / "teams.csv")
        codes = clubs.set_index("id", verify_integrity=True).code.to_dict()
        f = pd.read_csv(folder / "fixtures.csv")
        f["kickoff_time"] = pd.to_datetime(f.kickoff_time, utc=True)
        pairs = {(a, b) for a in codes for b in codes if a != b}
        require(len(codes) == clubs.code.nunique() == 20 and not clubs.id.isna().any(),
                f"{season}: invalid team identifiers")
        require(len(f) == len(pairs) and set(zip(f.team_h, f.team_a)) == pairs
                and f.id.is_unique and f.id.notna().all(), f"{season}: invalid schedule")
        require(f.event.isin(range(1, cfg.TOTAL_GAMEWEEKS + 1)).all()
                and f.finished.isin([True, False]).all(), f"{season}: check fixture status")
        done = f[f.finished].sort_values(["kickoff_time", "id"])
        scores = done[["team_h_score", "team_a_score"]]
        require(((scores >= 0) & (scores % 1 == 0)).all().all()
                and done.kickoff_time.notna().all(), f"{season}: invalid results")
        require(season == cfg.LIVE_SEASON or len(done) == len(f), f"{season}: incomplete history")

        schedule, history = defaultdict(list), defaultdict(list)
        for g in f.itertuples():
            schedule[g.event, g.team_h].append((g.team_a, 1))
            schedule[g.event, g.team_a].append((g.team_h, 0))

        for w in range(1, cfg.TOTAL_GAMEWEEKS + 1):
            for g in done[done.event == w].itertuples():
                for home in (1, 0):
                    a, b = (g.team_h, g.team_a) if home else (g.team_a, g.team_h)
                    gf, ga = (g.team_h_score, g.team_a_score) if home else (g.team_a_score, g.team_h_score)
                    row = dict(season=season, fixture_id=g.id, team_id=a, opponent_id=b,
                               gameweek=w, kickoff_time=g.kickoff_time, is_home=home,
                               goals_scored=gf, goals_conceded=ga, goal_difference=gf-ga,
                               league_points=3 if gf > ga else int(gf == ga),
                               win=int(gf > ga), draw=int(gf == ga), loss=int(gf < ga),
                               scored=int(gf > 0), clean_sheet=int(ga == 0))
                    history[a].append(row)
                    matches.append(row)
                a, b = codes[g.team_a], codes[g.team_h]
                x, y = 10 ** (ratings[a] / 400), 10 ** (ratings[b] / 400)
                away_score = 0.5 if g.team_a_score == g.team_h_score else float(g.team_a_score > g.team_h_score)
                delta = ELO_K * (away_score - x / (x + y))
                ratings[a] += delta
                ratings[b] -= delta

            split = cfg.get_split(season, w)
            if split is None:
                continue
            past = f[f.event <= w]
            if split == "live" and (not past.finished.all() or not (past.event == w).any()):
                print(f"{season}: live GW{w} excluded, {(~past.finished).sum()} incomplete fixtures")
                continue
            future = f[f.event > w]
            require(past.kickoff_time.max() < future.kickoff_time.min(),
                    f"{season} GW{w}: kickoff overlap or missing timing")
            if split == "validation":
                require(w + cfg.HORIZON <= cfg.VALIDATION_END_GW, "Validation crosses test")
            if split == "test":
                require(w + 1 >= cfg.TEST_START_GW, "Test crosses validation")

            stats = {a: summarize([r for r in history[a] if r["gameweek"] > w - cfg.LOOKBACK],
                                  ratings[codes[a]]) for a in codes}
            for a in codes:
                key = dict(season=season, cutoff_gw=w, team_id=a)
                teams.append({**key, **stats[a]})
                for h in range(1, cfg.HORIZON + 1):
                    games = schedule[w+h, a]
                    home = sum(flag for _, flag in games)
                    item = dict(**key, horizon=h, target_gw=w+h, fixture_count=len(games),
                                home_count=home, away_count=len(games)-home, is_blank=int(not games))
                    for name in OPP_STATS:
                        item["opp_" + name] = fmean(stats[b][name] for b, _ in games) if games else np.nan
                    item["elo_difference"] = stats[a]["elo_rating"] - item["opp_elo_rating"]
                    opponents.append(item)
    return matches, teams, opponents


def model_table(teams, opponents):
    """Fill only structural nulls in a separate, horizon-level model input."""
    t = teams.copy()
    for metric in ("avg_goals_scored", "avg_goals_conceded"):
        for venue in ("home_", "away_"):
            col = venue + metric
            t[col] = t[col].fillna(t[metric])
    joined = opponents.merge(t, on=cfg.TEAM_KEYS, how="left", validate="many_to_one")
    blank = joined.is_blank == 1
    cols = ["opp_" + m for m in OPP_STATS] + ["elo_difference"]
    require(joined.loc[blank, cols].isna().all().all(), "Unexpected opponent in blank week")
    joined.loc[blank, cols] = 0  # Sentinel only. Use is_blank to identify these rows.
    require(np.isfinite(joined.drop(columns="season").to_numpy()).all(), "Missing or infinite model input")
    return joined.sort_values(cfg.OPPONENT_KEYS)


def main():
    expected = replay()
    tables = []
    for name, keys, rows in zip(["team_matches", "team_features", "opponent_features"],
                                 [MATCH_KEYS, cfg.TEAM_KEYS, cfg.OPPONENT_KEYS], expected):
        data = pd.read_csv(PROCESSED_DIR / (name + ".csv"))
        if name == "team_matches":
            data["kickoff_time"] = pd.to_datetime(data.kickoff_time, utc=True)
        compare(data, rows, keys)
        print(f"PASS {name}: {len(data)} rows, {data.isna().sum().sum()} expected nulls")
        tables.append(data)
    _, teams, opponents = tables
    joined = model_table(teams, opponents)
    splits = [cfg.get_split(r.season, r.cutoff_gw) for r in joined.itertuples()]
    print(pd.crosstab(pd.Series(splits, name="split"), joined.fixture_count.reset_index(drop=True)))
    output = PROCESSED_DIR / "team_opponent_features.csv"
    joined.to_csv(output, index=False)
    print(f"PASS {len(joined)} joined rows, no nulls. Saved {output}")
    print("Limits: final schedule only. Deadline availability and player joins are unverified.")


if __name__ == "__main__":
    main()

