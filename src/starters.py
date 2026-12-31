from pathlib import Path

import pandas as pd

PLAYER_URL = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/player_stats/csv/player_stats_{}.csv"
PLAYERS = Path(__file__).parent.parent / "data" / "players"
OFFENSE = [
    "completion_player", "incompletion_player", "interception_thrown_player",
    "rush_player", "reception_player", "target_player",
]


def load_usage():
    """How many plays each offensive player was part of in each game."""
    PLAYERS.mkdir(parents=True, exist_ok=True)
    all_usage = []

    for year in range(2021, 2027):
        path = PLAYERS / f"usage_{year}.csv"
        if not path.exists():
            plays = pd.read_csv(PLAYER_URL.format(year), usecols=["game_id", "team"] + OFFENSE, low_memory=False)
            # Stack the six player columns into one, then count each player's plays
            players = plays.melt(id_vars=["game_id", "team"], value_vars=OFFENSE, value_name="player")
            players = players.dropna(subset=["player"])
            usage = players.groupby(["game_id", "team", "player"]).size().reset_index(name="plays")
            usage.to_csv(path, index=False)
        all_usage.append(pd.read_csv(path))

    return pd.concat(all_usage, ignore_index=True)


def add_starters_missing(df, starters=5):
    """Share of a team's offense that belongs to top players who aren't in this game."""
    plays_by_game = {}
    for row in load_usage().itertuples():
        plays_by_game.setdefault((row.game_id, row.team), {})[row.player] = row.plays

    missing = {}
    for (team, season), team_season in df.sort_values("date").groupby(["team", "season"]):
        season_total = {}  # plays so far this season, by player
        for game_id in team_season["game_id"]:
            tonight = plays_by_game.get((game_id, team), {})
            if season_total and tonight:
                top_players = sorted(season_total, key=season_total.get, reverse=True)[:starters]
                missing_plays = sum(season_total[player] for player in top_players if player not in tonight)
                missing[(game_id, team)] = missing_plays / sum(season_total.values())
            for player, count in tonight.items():
                season_total[player] = season_total.get(player, 0) + count

    df["starters_missing"] = [missing.get(key, 0) for key in zip(df["game_id"], df["team"])]
    return df