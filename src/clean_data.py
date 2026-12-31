from load_data import load_games
from pathlib import Path
import pandas as pd

PROCESSED = RAW = Path(__file__).parent.parent / "data" / "processed"

def clean_games(include_upcoming=False):
    path =  PROCESSED / "all_games_cleaned.csv"

    if path.exists():
        games = pd.read_csv(path, parse_dates=["start_date"])
    else:
        games = load_games()
        games = games[(games["home_division"] == "fbs") & (games["away_division"] == "fbs")]

        canceled = games["home_points"].isna() & (games["season"] < 2026)
        games = games[~canceled]

        games["start_date"] = pd.to_datetime(games["start_date"], utc=True)
        games.sort_values("start_date")

        PROCESSED.mkdir(parents=True, exist_ok=True)
        games.to_csv(path, index=False)

    if not include_upcoming:
        games = games.dropna(subset=["home_points", "away_points"])

    return games

if __name__ == "__main__":
    print("Finished games:", clean_games().shape)
    print("With upcoming:", clean_games(include_upcoming=True).shape)