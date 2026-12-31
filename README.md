# Citrus Bowl predictor

This project predicts the winner and score of college football games. I built it to predict Wisconsin vs. Oklahoma in the Citrus Bowl on January 2, 2027 (roll badge). It learns from FBS games played since 2021.

## Prediction

| Who | Wisconsin | Oklahoma |
|---|---|---|
| Me | 21 | 17 |
| My model | 27 | 24 |
| Claude's model | 18 | 17 |
| Bookmakers | 17 | 20 |

The bookmakers' score is worked out from Oklahoma being favored by 3 with a 37.5 point total.

**Result:** to be added after the game.

The prediction depends on who plays:

| Lineup | Model's score | Wisconsin's chance to win |
|---|---|---|
| Everyone plays | Wisconsin 24.3, Oklahoma 24.2 | 48.4% |
| Oklahoma is missing Isaiah Sategna and Tory Blaylock | Wisconsin 24.3, Oklahoma 23.4 | 52.0% |
| Wisconsin is also missing Abu Sama | Wisconsin 23.9, Oklahoma 23.4 | 50.1% |

My model's pick uses the second lineup, based on news reports from December 31, 2026. The 27 to 24 score is the common final score that best fits the model's prediction.

The score and the win chance come from two separate models, so they can disagree a little when a game is close.

## Last time they played

Oklahoma beat Wisconsin 21 to 7 in Norman on September 19, 1970. The Sooners also won the only other game, 48 to 21 in Madison in 1969. The Citrus Bowl is the third meeting, and Wisconsin has never beaten Oklahoma. ([Wisconsin's records](https://uwbadgers.com/sports/football/opponent-history/oklahoma/64), [Oklahoma's records](https://soonersports.com/sports/football/opponent-history/wisconsin/284))

The model does not use these games. Its data starts in 2021.

## How well it works

I trained each model on 2021 to 2025 and tested it on 581 games from 2026.

| Model | Winners picked | Brier score |
|---|---|---|
| Always pick the home team | 57% | 0.245 |
| Elo and home field only | 71% | 0.200 |
| **Match model, used for the win chance** | 69% | 0.199 |
| **Team model, used for the score** | 70% | Not measured |
| XGBoost, small trees | 69% | 0.201 |
| XGBoost, default settings | 66% | 0.238 |

The Brier score measures how far the predicted chances were from the results. Lower is better. The team model predicts points and not chances, so it has no Brier score. Its pick is the team it gives more points.

Elo, the match model and the team model are nearly tied.

The team model misses each team's points by 9.0 on average. Guessing the average score every time misses by about 10.2.

### Fixing the neutral site

The Citrus Bowl is at a neutral site, but the data still lists Wisconsin as the home team. My first score model gave the listed home team extra points because of that. Swapping the two teams changed who it predicted to win.

The team model fixes this. It looks at one team at a time and knows if that team is home, away or at a neutral site. In 211 neutral site games from 2023 to 2026, it picked 64.5% of winners. The first score model picked 59.7%.

### Training on just Wisconsin and Oklahoma

I also tried training the score model on only the games these two teams played. I tested both versions on 68 of their games from 2023 to 2026.

| Trained on | Average miss per team | Citrus Bowl prediction |
|---|---|---|
| **Every FBS team, used here** | **9.1 points** | Wisconsin 24.3, Oklahoma 23.4 |
| Only Wisconsin and Oklahoma games | 9.5 points | Wisconsin 19.7, Oklahoma 18.6 |

I kept the version trained on every team because it missed by less. The smaller one had only 104 games to learn from. Both have Wisconsin winning by about 1 point.

## What the model looks at

Each number uses only games played before the one being predicted.

- Elo rating, a measure of team strength
- Points scored and allowed over the last 3 games
- Points scored and allowed over the season
- Average Elo rating of past opponents
- Days since the last game
- Share of the offense that is missing
- Location, which is home, away or neutral
- The opponent's Elo rating and points allowed, for the score only

## Run it

You need Python 3.9 or newer.

```bash
git clone https://github.com/andrewflaig-dev/predict-citrus-bowl.git
cd predict-citrus-bowl
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/predict.py
```

The first run downloads about 320 MB of player data and takes a few minutes. Later runs use saved copies in `data/`.

To test the match model, run `python3 src/train.py`.

## Files

| File | What it does |
|---|---|
| `src/load_data.py` | Downloads and saves game results |
| `src/clean_data.py` | Keeps FBS games, fixes dates and removes canceled games |
| `src/starters.py` | Measures how much of each offense is missing |
| `src/features.py` | Builds the numbers the models learn from |
| `src/train.py` | Trains the models and tests the match model |
| `src/predict.py` | Predicts the Citrus Bowl winner and score |
| `src/likely_scores.py` | Finds real final scores close to the prediction |

## Limits

- The model cannot see missing defenders or linemen. The data has no tackles or blocks.
- For past games, a player with no passes, runs or targets counts as missing, even if he played.
- For upcoming games, I enter missing players by hand in `src/predict.py`.
- The score may be a little high. In past games where both teams allowed 20 points or fewer per game, the predicted total was about 2.5 points too high.
- The win chance still treats Wisconsin as the listed home team. Swapping the teams lowers it by about 2 points.
- It does not know about weather, coaching changes or injuries to players who still play.

## Data

Game and player data comes from [cfbfastR-data](https://github.com/sportsdataverse/cfbfastR-data).
