from clean_data import clean_games
from features import build_matchups, build_teams
from likely_scores import likely_scores
from train import MATCH_COLUMNS, TEAM_COLUMNS, train_match_model, train_score_model, train_team_model

# Name, share of Wisconsin's offense missing, share of Oklahoma's offense missing
SCENARIOS = [
    ("Everyone plays", 0, 0),
    ("Oklahoma missing Sategna and Blaylock", 0, 0.154),
    ("Same, and Wisconsin missing Sama", 0.082, 0.154),
]

def predict_points(team_model, team, missing):
    team = team.copy()
    team["starters_missing"] = missing
    return team_model.predict(team[TEAM_COLUMNS])[0]

def predict_win_chance(match_model, citrus_bowl, wisconsin_out, oklahoma_out):
    citrus_bowl = citrus_bowl.copy()
    citrus_bowl["starters_missing_diff"] = wisconsin_out - oklahoma_out
    return match_model.predict_proba(citrus_bowl[MATCH_COLUMNS])[0,1]

if __name__ == "__main__":
    finished = clean_games()
    match_model = train_match_model(build_matchups(finished).dropna(subset=MATCH_COLUMNS))
    team_model = train_team_model(build_teams(finished).dropna(subset=TEAM_COLUMNS))

    upcoming = clean_games(include_upcoming=True)
    matchups = build_matchups(upcoming)
    citrus_bowl = matchups[
        (matchups["season"] == 2026)
        & (matchups["home_team"] == "Wisconsin")
        & (matchups["away_team"] == "Oklahoma")
    ]

    teams = build_teams(upcoming)
    teams = teams[teams["season"] == 2026]
    wisconsin = teams[(teams["team"] == "Wisconsin") & (teams["opponent"] == "Oklahoma")]
    oklahoma = teams[(teams["team"] == "Oklahoma") & (teams["opponent"] == "Wisconsin")]

    for name, wisconsin_out, oklahoma_out in SCENARIOS:
        wisconsin_points = predict_points(team_model, wisconsin, wisconsin_out)
        oklahoma_points = predict_points(team_model, oklahoma, oklahoma_out)
        win_chance = predict_win_chance(match_model, citrus_bowl, wisconsin_out, oklahoma_out)

        print(f"\n{name}")
        print(f"  Wisconsin {wisconsin_points:.1f}, Oklahoma {oklahoma_points:.1f}   Wisconsin win chance {win_chance:.1%}")
        print("  Most realistic scores:")
        for home, away in likely_scores(finished, wisconsin_points, oklahoma_points)[:3]:
            print(f"    Wisconsin {home}, Oklahoma {away}")