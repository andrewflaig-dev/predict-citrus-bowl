# Citrus Bowl predictor

This project predicts the winner and score of college football games. I built it to predict Wisconsin vs. Oklahoma in the Citrus Bowl on January 2, 2027 (roll badge). It learns from FBS games played since 2021.

## Prediction

| Who | Wisconsin | Oklahoma |
|---|---|---|
| Me | 28 | 17 |
| My model | 24 | 21 |
| Claude's model | 18 | 17 |
| Bookmakers | 17 | 20 |

The bookmakers' score is worked out from Oklahoma being favored by 3 with a 37.5 point total.

**Result:** to be added after the game.

The prediction depends on who plays:

| Lineup | Model's score | Wisconsin's chance to win |
|---|---|---|
| Everyone plays | Wisconsin 22.0, Oklahoma 21.4 | 48.4% |
| Oklahoma is missing Isaiah Sategna and Tory Blaylock | Wisconsin 22.3, Oklahoma 20.9 | 52.0% |
| Wisconsin is also missing Abu Sama | Wisconsin 21.8, Oklahoma 21.2 | 50.1% |

My model's pick uses the second lineup, based on news reports from December 31, 2026. The 24 to 21 score is the common final score that best fits the model's prediction.

## How well it works

I trained each model on 2021 to 2025 and tested it on 581 games from 2026.

| Model | Winners picked | Brier score |
|---|---|---|
| Always pick the home team | 57.3% | 0.245 |
| Elo and home field only | 70.6% | 0.200 |
| **Logistic regression, used here** | 69.0% | **0.199** |
| XGBoost, small trees | 69.5% | 0.201 |
| XGBoost, default settings | 67.1% | 0.237 |

The Brier score measures how far the predicted chances were from the results. Lower is better. The top three models are nearly tied.

The score model misses each team's points by 8.9 on average. Guessing the average score every time misses by about 10.

## What the model looks at

Each number uses only games played before the one being predicted.

- Elo rating, a measure of team strength
- Points scored and allowed over the last 3 games
- Points scored and allowed over the season
- Average Elo rating of past opponents
- Days since the last game
- Share of the offense that is missing
- Home field

## Run it

You need Python 3.9 or newer.

```bash
git clone https://github.com/andrewflaig-dev/predict-citrus-bowl.git
cd predict-citrus-bowl
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/what_if.py
```

The first run downloads about 320 MB of player data and takes a few minutes. Later runs use saved copies in `data/`.

On a Mac, XGBoost may also need `brew install libomp`.

## Files

| File | What it does |
|---|---|
| `src/load_data.py` | Downloads and saves game results |
| `src/clean_data.py` | Keeps FBS games and fixes dates |
| `src/starters.py` | Measures how much of each offense is missing |
| `src/features.py` | Builds the numbers the models learn from |
| `src/train.py` | Trains and tests the winner model |
| `src/predict.py` | Predicts the Citrus Bowl winner |
| `src/predict_score.py` | Trains and tests the score model, then predicts the score |
| `src/likely_scores.py` | Finds real final scores close to the prediction |
| `src/what_if.py` | Predicts the game with different players missing |
| `src/try_xgboost.py` | Compares XGBoost with logistic regression |

## Limits

- The model cannot see missing defenders or linemen. The data has no tackles or blocks.
- For past games, a player with no passes, runs or targets counts as missing, even if he played.
- For upcoming games, I enter missing players by hand in `src/what_if.py`.
- It does not know about weather, coaching changes or injuries to players who still play.

## Data

Game and player data comes from [cfbfastR-data](https://github.com/sportsdataverse/cfbfastR-data).
