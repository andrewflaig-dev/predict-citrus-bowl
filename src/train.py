from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from clean_data import clean_games
from features import FEATURES, build_matchups

MATCH_COLUMNS = [feature + "_diff" for feature in FEATURES] + ["home_field"]

SCORE_COLUMNS = (
    [feature + "_home" for feature in FEATURES]
    + [feature + "_away" for feature in FEATURES]
    + ["home_field"]
)

TEAM_COLUMNS = FEATURES + [
    "opp_pa_last3",
    "opp_pa_season",
    "opp_elo",
    "at_home",
    "at_away",
    "at_neutral",
]

def split_games(matchups, model_type = "match"):
    if model_type == "match":
        matchups = matchups.dropna(subset=MATCH_COLUMNS)
    else:
        matchups = matchups.dropna(subset=SCORE_COLUMNS)

    train = matchups[matchups["season"] < 2026]
    test = matchups[matchups["season"] >= 2026]
    return train, test

def train_match_model(train):
    match_model = make_pipeline(
        StandardScaler(),
        LogisticRegression()
    )
    match_model.fit(train[MATCH_COLUMNS], train["home_won"])
    return match_model

def train_score_model(train):
    home_model = make_pipeline(
        StandardScaler(),
        LinearRegression()
    )

    away_model = make_pipeline(
        StandardScaler(),
        LinearRegression()
    )

    home_model.fit(train[SCORE_COLUMNS], train["home_points"])
    away_model.fit(train[SCORE_COLUMNS], train["away_points"])

    return home_model, away_model

def train_team_model(train):
    team_model = make_pipeline(
        StandardScaler(),
        LinearRegression()
    )

    team_model.fit(train[TEAM_COLUMNS], train["points_for"])
    return team_model

if __name__ == "__main__":
    train, test = split_games(build_matchups(clean_games()))
    model = train_match_model(train)

    win_chance = model.predict_proba(test[MATCH_COLUMNS])[:, 1]
    print("Train games:", len(train), " Test games:", len(test))
    print("Always pick home:", test["home_won"].mean())
    print("Accuracy:", ((win_chance > 0.5) == test["home_won"]).mean())
    print("Brier:", ((win_chance - test["home_won"]) ** 2).mean())

    weights = model.named_steps["logisticregression"].coef_[0]
    for column, weight in zip(MATCH_COLUMNS, weights):
        print(f"{column:22s} {weight:+.2f}")