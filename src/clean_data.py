from load_data import load_games
import pandas as pd

def clean_games():
    games = load_games()

    games = games.dropna(subset=["home_points", "away_points"])
    games = games[(games["home_division"] == "fbs") & (games["away_division"] == "fbs")]
    games["start_date"] = pd.to_datetime(games["start_date"], utc=True)
    games.sort_values("start_date")

    return games

if __name__ == "__main__":
    games = clean_games()
    print(games.shape)
    print(games["start_date"].min(), games["start_date"].max())
