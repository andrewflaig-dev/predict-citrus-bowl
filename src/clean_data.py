from load_data import load_games
import pandas as pd

def clean_games(include_upcoming=False):
    games = load_games()

    if not include_upcoming:
        games = games.dropna(subset=["home_points", "away_points"])
        
    games = games[(games["home_division"] == "fbs") & (games["away_division"] == "fbs")]
    games["start_date"] = pd.to_datetime(games["start_date"], utc=True)
    games.sort_values("start_date")

    return games