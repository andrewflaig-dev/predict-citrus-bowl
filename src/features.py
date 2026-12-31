import pandas as pd
from clean_data import clean_games
from starters import add_starters_missing
from pathlib import Path
import numpy as np

FEATURES = ["elo", "pf_last3", "pa_last3", "pf_season", "pa_season",
            "opp_elo_season", "rest_days", "starters_missing"]

FEATURE_DATA = Path(__file__).parent.parent / "data" / "processed"


def team_games(games):
    """Turn each game into two rows, one per team."""
    home = pd.DataFrame({
        "game_id": games["game_id"],
        "season": games["season"],
        "date": games["start_date"],
        "team": games["home_team"],
        "opponent": games["away_team"],
        "points_for": games["home_points"],
        "points_against": games["away_points"],
        "elo": games["home_pregame_elo"],
        "opp_elo": games["away_pregame_elo"],
        "location": np.where(games["neutral_site"], "neutral", "home"),
    })
    away = pd.DataFrame({
        "game_id": games["game_id"],
        "season": games["season"],
        "date": games["start_date"],
        "team": games["away_team"],
        "opponent": games["home_team"],
        "points_for": games["away_points"],
        "points_against": games["home_points"],
        "elo": games["away_pregame_elo"],
        "opp_elo": games["home_pregame_elo"],
        "location": np.where(games["neutral_site"], "neutral", "away"),
    })
    both = pd.concat([home, away], ignore_index=True)
    both = pd.get_dummies(both, columns=["location"], prefix="at", dtype=int)
    return both.sort_values(["team", "date"])

def build_teams(games):
    teams = team_games(games)
    teams = add_features(teams)
    teams = add_opponent(teams)
    return teams

def add_features(df):
    by_season = df.groupby(["team", "season"])

    # recent games
    df["pf_last3"] = by_season["points_for"].transform(lambda scores: scores.shift(1).rolling(3).mean())
    df["pa_last3"] = by_season["points_against"].transform(lambda scores: scores.shift(1).rolling(3).mean())

    # season so far
    df["pf_season"] = by_season["points_for"].transform(lambda scores: scores.shift(1).expanding().mean())
    df["pa_season"] = by_season["points_against"].transform(lambda scores: scores.shift(1).expanding().mean())
    df["opp_elo_season"] = by_season["opp_elo"].transform(lambda ratings: ratings.shift(1).expanding().mean())

    # days since last game
    df["rest_days"] = by_season["date"].diff().dt.days

    return add_starters_missing(df)

def add_opponent(df):
    """Give each team its opponent's defense numbers."""
    opponent = df[["game_id", "team", "pa_last3", "pa_season"]]
    opponent = opponent.rename(columns={
        "team": "opponent",
        "pa_last3": "opp_pa_last3",
        "pa_season": "opp_pa_season",
    })
    return df.merge(opponent, on=["game_id", "opponent"])


def build_matchups(games):
    """One row per game, with both teams' features."""
    df = add_features(team_games(games))
    stats = df[["game_id", "team"] + FEATURES]

    matchups = games[["game_id", "season", "start_date", "neutral_site",
                      "home_team", "away_team", "home_points", "away_points"]]

    # Attach each team's features to the game
    matchups = matchups.merge(stats.rename(columns={"team": "home_team"}), on=["game_id", "home_team"])
    matchups = matchups.merge(stats.rename(columns={"team": "away_team"}), on=["game_id", "away_team"],
                              suffixes=("_home", "_away"))

    # Home team minus away team
    for feature in FEATURES:
        matchups[feature + "_diff"] = matchups[feature + "_home"] - matchups[feature + "_away"]

    matchups["home_field"] = (~matchups["neutral_site"].astype(bool)).astype(int)
    matchups["home_won"] = (matchups["home_points"] > matchups["away_points"]).astype(int)

    return matchups


if __name__ == "__main__":
    matchups = build_matchups(clean_games())
    print(matchups.shape)
    columns = ["away_team", "elo_diff", "pf_season_home", "pa_season_home", "starters_missing_home", "home_won"]
    wisconsin_home = (matchups["home_team"] == "Wisconsin") & (matchups["season"] == 2026)
    print(matchups.loc[wisconsin_home, columns].round(2).to_string(index=False))
    print(team_games(clean_games()).filter(like="at_").sum())
    teams = add_opponent(add_features(team_games(clean_games(include_upcoming=True))))
    wisconsin = teams[teams["team"] == "Wisconsin"].tail(1)
    print(wisconsin[["opponent", "pa_season", "opp_pa_season", "opp_pa_last3"]].round(1))