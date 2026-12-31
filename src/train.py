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