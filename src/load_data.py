import pandas as pd
from pathlib import Path

base = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/schedules/csv/cfb_schedules_{}.csv"
RAW = Path(__file__).parent.parent / "data" / "raw"

def load_games():
    all_games = []

    for year in range(2021,2027):
        path = RAW / f"games_{year}.csv"

        RAW.mkdir(parents=True, exist_ok=True)

        if not path.exists():
            url = base.format(year)
            pd.read_csv(url, low_memory=False).to_csv(path, index=False)

        curr_games = pd.read_csv(path, low_memory=False)
        all_games.append(curr_games)
        
    return pd.concat(all_games, ignore_index=True)

if __name__ == "__main__":
    games = load_games()
    print(games.shape)
    print(games["season"].value_counts().sort_index())