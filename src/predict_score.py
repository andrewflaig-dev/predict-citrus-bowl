from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from clean_data import clean_games
from likely_scores import likely_scores
from features import FEATURES, build_matchups

SCORE_COLUMNS = (
    [feature + "_home" for feature in FEATURES]
    + [feature + "_away" for feature in FEATURES]
    + ["home_field"]
)


def train_score_model(games, target):
    """Learn to predict one score column: home_points or away_points."""
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(games[SCORE_COLUMNS], games[target])
    return model


if __name__ == "__main__":
    finished = build_matchups(clean_games()).dropna(subset=SCORE_COLUMNS)

    # Test: learn from past seasons, check on 2026
    train = finished[finished["season"] < 2026]
    test = finished[finished["season"] == 2026]
    for target in ["home_points", "away_points"]:
        model = train_score_model(train, target)
        model_miss = (model.predict(test[SCORE_COLUMNS]) - test[target]).abs().mean()
        average_miss = (train[target].mean() - test[target]).abs().mean()
        print(f"{target}: off by {model_miss:.1f}   (always guessing the average: {average_miss:.1f})")

    # Predict: learn from every finished game
    matchups = build_matchups(clean_games(include_upcoming=True))
    citrus_bowl = matchups[
        (matchups["season"] == 2026)
        & (matchups["home_team"] == "Wisconsin")
        & (matchups["away_team"] == "Oklahoma")
    ]
    wisconsin = train_score_model(finished, "home_points").predict(citrus_bowl[SCORE_COLUMNS])[0]
    oklahoma = train_score_model(finished, "away_points").predict(citrus_bowl[SCORE_COLUMNS])[0]
    print(f"Wisconsin {wisconsin:.1f}, Oklahoma {oklahoma:.1f}")

    print("Most realistic scores:")
    for home, away in likely_scores(finished, wisconsin, oklahoma)[:5]:
        print(f"  Wisconsin {home}, Oklahoma {away}")