"""Acquire and inspect FPL fixtures and teams. Run with python team_features.py."""

from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

from config import LIVE_CUTOFF, LIVE_SEASON, SEASONS, TOTAL_GAMEWEEKS

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
BASE_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
REQUIRED_COLUMNS = {
    "fixtures.csv": {"id", "event", "kickoff_time", "finished", "team_h", "team_a",
                     "team_h_score", "team_a_score"},
    "teams.csv": {"id", "name"},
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


def inspect_season(season):
    fixtures, teams = load_season_data(season)
    scored = fixtures[["team_h_score", "team_a_score"]].notna().all(axis=1)
    complete = fixtures["finished"].eq(True) & scored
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


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    download_data()
    for season in SEASONS:
        inspect_season(season)

