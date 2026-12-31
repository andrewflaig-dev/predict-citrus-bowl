from clean_data import clean_games
from features import build_matchups
from train import MODEL_COLUMNS, train_model

if __name__ == "__main__":
    # Learn from every finished game
    finished = build_matchups(clean_games()).dropna(subset=MODEL_COLUMNS)
    model = train_model(finished)

    # Find the Citrus Bowl, which hasn't been played yet
    matchups = build_matchups(clean_games(include_upcoming=True))
    citrus_bowl = matchups[
        (matchups["season"] == 2026)
        & (matchups["home_team"] == "Wisconsin")
        & (matchups["away_team"] == "Oklahoma")
    ]

    print(citrus_bowl[MODEL_COLUMNS].round(1).T.to_string(header=False))
    win_chance = model.predict_proba(citrus_bowl[MODEL_COLUMNS])[0, 1]
    print(f"Wisconsin win chance: {win_chance:.1%}")