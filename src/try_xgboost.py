from xgboost import XGBClassifier

from clean_data import clean_games
from features import build_matchups
from train import MODEL_COLUMNS, split_games, train_model

def show_scores(name, model, games):
    win_chance = model.predict_proba(games[MODEL_COLUMNS])[:,1]
    accuracy = ((win_chance > 0.5) == games["home_won"]).mean()
    brier = ((win_chance - games["home_won"]) ** 2).mean()
    print(f"{name:30s} accuracy {accuracy:.3f}   brier {brier:.3f}")

if __name__ == "__main__":
    train, test = split_games(build_matchups(clean_games()))

    models = {
        "Logistic regression": train_model(train),
        "XGBoost (default)": XGBClassifier(random_state=1),
        "XGBoost (small trees)": XGBClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.05, random_state=1
        ),
    }

    for name, model in models.items():
        model.fit(train[MODEL_COLUMNS], train["home_won"])
        show_scores(name + ", train", model, train)
        show_scores(name + ", test", model, test)