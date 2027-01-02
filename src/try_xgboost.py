from xgboost import XGBClassifier, XGBRegressor

from clean_data import clean_games
from features import build_matchups, build_teams
from train import MATCH_COLUMNS, TEAM_COLUMNS, split_games, train_match_model, train_team_model

SMALL_TREES = {"n_estimators": 150, "max_depth": 2, "learning_rate": 0.05, "random_state": 1}

def show_winners(name, model, games):
    win_chance = model.predict_proba(games[MATCH_COLUMNS])[:, 1]
    accuracy = ((win_chance > 0.5) == games["home_won"]).mean()
    brier = ((win_chance - games["home_won"]) ** 2).mean()
    print(f"{name:30s} accuracy {accuracy:.3f}   brier {brier:.3f}")


def show_points(name, model, teams):
    miss = (model.predict(teams[TEAM_COLUMNS]) - teams["points_for"]).abs().mean()
    print(f"{name:30s} average miss {miss:.2f} points")

if __name__ == "__main__":
    games = clean_games()

    print("Who wins")
    train, test = split_games(build_matchups(games))
    match_models = {
        "Logistic regression": train_match_model(train),
        "XGBoost (default)": XGBClassifier(random_state=1).fit(train[MATCH_COLUMNS], train["home_won"]),
        "XGBoost (small trees)": XGBClassifier(**SMALL_TREES).fit(train[MATCH_COLUMNS], train["home_won"]),
    }
    for name, model in match_models.items():
        show_winners(name + ", train", model, train)
        show_winners(name + ", test", model, test)

    print("\nPoints per team")
    teams = build_teams(games).dropna(subset=TEAM_COLUMNS)
    train = teams[teams["season"] < 2026]
    test = teams[teams["season"] >= 2026]
    team_models = {
        "Linear regression": train_team_model(train),
        "XGBoost (default)": XGBRegressor(random_state=1).fit(train[TEAM_COLUMNS], train["points_for"]),
        "XGBoost (small trees)": XGBRegressor(**SMALL_TREES).fit(train[TEAM_COLUMNS], train["points_for"]),
    }
    for name, model in team_models.items():
        show_points(name + ", train", model, train)
        show_points(name + ", test", model, test)