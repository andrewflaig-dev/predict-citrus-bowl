import pandas as pd
from clean_data import clean_games

def team_games(games):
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
    })
    both = pd.concat([home, away], ignore_index=True)
    return both.sort_values(["team", "date"])

def add_features(df):
    df["margin"] = df["points_for"] - df["points_against"]
    by_season = df.groupby(["team", "season"])

    # recent games
    df["pf_last3"] = by_season["points_for"].transform(lambda s: s.shift(1).rolling(3).mean())
    df["pa_last3"] = by_season["points_against"].transform(lambda s: s.shift(1).rolling(3).mean())

    # season so far
    df["margin_season"] = by_season["margin"].transform(lambda s: s.shift(1).expanding().mean())
    df["opp_elo_season"] = by_season["opp_elo"].transform(lambda s: s.shift(1).expanding().mean())
    df["pf_season"] = by_season["points_for"].transform(lambda scores: scores.shift(1).expanding().mean())
    df["pa_season"] = by_season["points_against"].transform(lambda scores: scores.shift(1).expanding().mean())

    # days since last game
    df["rest_days"] = by_season["date"].diff().dt.days

    return df

FEATURES = ["elo", "pf_last3", "pa_last3", "pf_season", "pa_season", "opp_elo_season", "rest_days"]

def build_matchups(games):
    df = add_features(team_games(games))
    stats = df[["game_id", "team"] + FEATURES]

    matchups = games[["game_id", "season", "start_date", "neutral_site",
                      "home_team", "away_team", "home_points", "away_points"]]

    matchups = matchups.merge(stats.rename(columns={"team": "home_team"}), on=["game_id", "home_team"])
    matchups = matchups.merge(stats.rename(columns={"team": "away_team"}), on=["game_id", "away_team"], suffixes=("_home", "_away"))

    for feature in FEATURES:
        matchups[feature + "_diff"] = matchups[feature + "_home"] - matchups[feature + "_away"]

    matchups["home_field"] = (~matchups["neutral_site"].astype(bool)).astype(int)
    matchups["home_won"] = (matchups["home_points"] > matchups["away_points"]).astype(int)

    return matchups