from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from clean_data import clean_games
from features import FEATURES, build_matchups

MODEL_COLUMNS = [feature + "_diff" for feature in FEATURES] + ["home_field"]

def split_games(matchups):
    matchups = matchups.dropna(subset=MODEL_COLUMNS)
    train = matchups[matchups["season"] < 2026]
    test = matchups[matchups["season"] >= 2026]
    return train, test

def train_model(train):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression()
    )
    model.fit(train[MODEL_COLUMNS], train["home_won"])
    return model

if __name__ == "__main__":
    train, test = split_games(build_matchups(clean_games()))
    model = train_model(train)

    win_chance = model.predict_proba(test[MODEL_COLUMNS])[:, 1]
    print("Train games:", len(train), " Test games:", len(test))
    print("Always pick home:", test["home_won"].mean())
    print("Accuracy:", ((win_chance > 0.5) == test["home_won"]).mean())
    print("Brier:", ((win_chance - test["home_won"]) ** 2).mean())

    weights = model.named_steps["logisticregression"].coef_[0]
    for column, weight in zip(MODEL_COLUMNS, weights):
        print(f"{column:22s} {weight:+.2f}")