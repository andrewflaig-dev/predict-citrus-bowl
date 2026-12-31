from clean_data import clean_games
from features import build_matchups
from likely_scores import likely_scores
from predict_score import SCORE_COLUMNS, train_score_model
from train import MODEL_COLUMNS, train_model

# Name, share of Wisconsin's offense missing, share of Oklahoma's offense missing
SCENARIOS = [
    ("Everyone plays", 0, 0),
    ("Oklahoma missing Sategna and Blaylock", 0, 0.154),
    ("Same, and Wisconsin missing Sama", 0.082, 0.154),
]


def predict_with(citrus_bowl, winner_model, home_model, away_model, wisconsin_out, oklahoma_out):
    """Predict the game if each team is missing this share of its offense."""
    game = citrus_bowl.copy()
    game["starters_missing_home"] = wisconsin_out
    game["starters_missing_away"] = oklahoma_out
    game["starters_missing_diff"] = wisconsin_out - oklahoma_out

    wisconsin = home_model.predict(game[SCORE_COLUMNS])[0]
    oklahoma = away_model.predict(game[SCORE_COLUMNS])[0]
    win_chance = winner_model.predict_proba(game[MODEL_COLUMNS])[0, 1]
    return wisconsin, oklahoma, win_chance


if __name__ == "__main__":
    games = clean_games()
    finished = build_matchups(games).dropna(subset=SCORE_COLUMNS)
    models = (
        train_model(finished),
        train_score_model(finished, "home_points"),
        train_score_model(finished, "away_points"),
    )

    matchups = build_matchups(clean_games(include_upcoming=True))
    citrus_bowl = matchups[
        (matchups["season"] == 2026)
        & (matchups["home_team"] == "Wisconsin")
        & (matchups["away_team"] == "Oklahoma")
    ]

    for name, wisconsin_out, oklahoma_out in SCENARIOS:
        wisconsin, oklahoma, win_chance = predict_with(citrus_bowl, *models, wisconsin_out, oklahoma_out)
        print(f"\n{name}")
        print(f"  Model: Wisconsin {wisconsin:.1f}, Oklahoma {oklahoma:.1f}   Wisconsin win chance {win_chance:.1%}")
        print("  Most realistic scores:")
        for home, away in likely_scores(games, wisconsin, oklahoma)[:3]:
            print(f"    Wisconsin {home}, Oklahoma {away}")