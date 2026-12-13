"""Shared FPL project configuration. All gameweek cutoffs are inclusive."""

LOOKBACK = 5
HORIZON = 5
TOTAL_GAMEWEEKS = 38
FIRST_CUTOFF = LOOKBACK
LAST_CUTOFF = TOTAL_GAMEWEEKS - HORIZON

TRAIN_SEASONS = ('2021-22', '2022-23', '2023-24', '2024-25')
VALIDATION_SEASON = '2025-26'
TEST_SEASON = '2025-26'
VALIDATION_END_GW = 19
TEST_START_GW = VALIDATION_END_GW + 1
LIVE_SEASON = '2026-27'
LIVE_CUTOFF = 10  # Last completed gameweek in the available 2026-27 data.
SEASONS = (*TRAIN_SEASONS, VALIDATION_SEASON, LIVE_SEASON)
RANDOM_SEED = 42

PLAYER_KEYS = ['season', 'cutoff_gw', 'player_id']
TEAM_KEYS = ['season', 'cutoff_gw', 'team_id']
OPPONENT_KEYS = [*TEAM_KEYS, 'horizon']
FINAL_KEYS = [*PLAYER_KEYS, 'horizon']


def historical_gameweeks(cutoff_gw):
    """The completed gameweeks used to compute historical form."""
    if not FIRST_CUTOFF <= cutoff_gw <= TOTAL_GAMEWEEKS:
        raise ValueError('Invalid historical cutoff')
    return range(cutoff_gw - LOOKBACK + 1, cutoff_gw + 1)


def target_gameweeks(cutoff_gw):
    """The five future gameweeks predicted from a single cutoff."""
    if not FIRST_CUTOFF <= cutoff_gw <= LAST_CUTOFF:
        raise ValueError('Cutoff does not allow a full forecast window')
    return range(cutoff_gw + 1, cutoff_gw + HORIZON + 1)


def get_historical_window(df, season, cutoff_gw):
    """Filter a DataFrame with standardized season and gameweek columns.

    Caller must ensure records were available at the prediction deadline.
    Gameweek filtering alone does not establish historical availability.
    """
    weeks = historical_gameweeks(cutoff_gw)
    return df.loc[(df['season'] == season) & df['gameweek'].isin(weeks)].copy()


def get_split(season, cutoff_gw):
    """Assign full target windows to a split; exclude boundary crossings."""
    if not FIRST_CUTOFF <= cutoff_gw <= LAST_CUTOFF:
        return None
    if season in TRAIN_SEASONS:
        return 'train'
    if season == VALIDATION_SEASON and cutoff_gw + HORIZON <= VALIDATION_END_GW:
        return 'validation'
    if season == TEST_SEASON and cutoff_gw + 1 >= TEST_START_GW:
        return 'test'
    if season == LIVE_SEASON and cutoff_gw == LIVE_CUTOFF:
        return 'live'  # Not a guarantee that source data is complete.
    return None


def get_cutoffs(season, split):
    """Return eligible cutoffs for the requested season and split."""
    if split not in ('train', 'validation', 'test', 'live'):
        raise ValueError('Unknown split')
    return [gw for gw in range(FIRST_CUTOFF, LAST_CUTOFF + 1)
            if get_split(season, gw) == split]
