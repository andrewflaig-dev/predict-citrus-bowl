from clean_data import clean_games
from features import build_matchups, build_teams
from train import MATCH_COLUMNS, TEAM_COLUMNS, train_match_model, train_team_model
from likely_scores import likely_scores

def predict_match():
    finished = build_matchups(clean_games()).dropna(subset=MATCH_COLUMNS)
    match_model = train_match_model(finished)

    matchups = build_matchups(clean_games(include_upcoming=True))
    citrus_bowl = matchups[
        (matchups["season"] == 2026)
        & (matchups["home_team"] == "Wisconsin")
        & (matchups["away_team"] == "Oklahoma")
    ]

    citrus_bowl = citrus_bowl.copy()
    citrus_bowl["starters_missing_diff"] = -0.154 # assuming no offensive starters are missing from WI

    # print(citrus_bowl[MATCH_COLUMNS].round(1).T.to_string(header=False))
    win_chance = match_model.predict_proba(citrus_bowl[MATCH_COLUMNS])[0, 1]
    print(f"Wisconsin win chance: {win_chance:.1%}")

def predict_score():
    finished = build_teams(clean_games()).dropna(subset=TEAM_COLUMNS)
    team_model = train_team_model(finished)

    teams = build_teams(clean_games(include_upcoming=True))
    teams = teams[teams["season"] == 2026]
    wisconsin = teams[(teams["team"] == "Wisconsin") & (teams["opponent"] == "Oklahoma")]
    oklahoma = teams[(teams["team"] == "Oklahoma") & (teams["opponent"] == "Wisconsin")]

    oklahoma = oklahoma.copy()
    oklahoma["starters_missing"] = 0.154 # percent of offense missing for game

    # print(citrus_bowl[SCORE_COLUMNS].round(1).T.to_string(header=False))
    wisconsin_points = team_model.predict(wisconsin[TEAM_COLUMNS])[0]
    oklahoma_points = team_model.predict(oklahoma[TEAM_COLUMNS])[0]

    print(f"Predicted Score: {wisconsin_points:.1f} - {oklahoma_points:.1f}, Wisconsin to Oklahoma")

    print("Most realistic scores:")
    for home, away in likely_scores(clean_games(), wisconsin_points, oklahoma_points)[:3]:
        print(f"  Wisconsin {home}, Oklahoma {away}")


if __name__ == "__main__":
    predict_match()
    predict_score()