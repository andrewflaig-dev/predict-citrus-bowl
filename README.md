# Citrus Bowl predictor

I'm a Badger, so I built a model to predict Wisconsin vs. Oklahoma in the Citrus Bowl on January 2, 2027. It predicts the winner and the score, and it learns from FBS games played since 2021.

## Prediction

| Who | Wisconsin | Oklahoma |
|---|---|---|
| My model | 27 | 24 |
| Me | 21 | 17 |
| Sportsbooks | 17 | 20 |

**Result:** to be added after the game.

My model gives Wisconsin a 52% chance to win. The sportsbooks' score is worked out from Oklahoma being favored by 3 with a 37.5 point total.

Wisconsin has never beaten Oklahoma. They played twice, and Oklahoma won 48 to 21 in 1969 and 21 to 7 in 1970. The model doesn't use those games. ([Wisconsin's records](https://uwbadgers.com/sports/football/opponent-history/oklahoma/64), [Oklahoma's records](https://soonersports.com/sports/football/opponent-history/wisconsin/284))

## Missing players change the pick

| Lineup | Predicted points | Wisconsin's chance to win |
|---|---|---|
| Everyone plays | Wisconsin 24.3, Oklahoma 24.2 | 48.4% |
| Oklahoma is missing Isaiah Sategna and Tory Blaylock | Wisconsin 24.3, Oklahoma 23.4 | 52.0% |
| Wisconsin is also missing Abu Sama | Wisconsin 23.9, Oklahoma 23.4 | 50.1% |

My pick uses the second lineup, based on news reports from December 31, 2026. Football scores are rarely 24 to 23, so I use the common final score that fits the prediction best, which is 27 to 24.

## How it works

There are two models:

- **Match model:** a logistic regression that gives the win chance. It compares the two teams.
- **Team model:** a linear regression that predicts points. It looks at one team at a time and knows if that team is home, away or at a neutral site.

They look at:

- Elo rating, a measure of team strength
- Points scored and allowed, over the last 3 games and the season
- Average Elo rating of past opponents
- Days since the last game
- Share of the offense that is missing
- Location
- The opponent's Elo rating and points allowed, for the team model only

Each number uses only games played before the one being predicted.

## How well it works

I trained on 2,868 games from 2021 to 2025 and tested on 581 games from 2026.

| Picking winners | Correct | Brier score |
|---|---|---|
| Always pick the home team | 57% | 0.245 |
| Elo and home field only | 71% | 0.200 |
| **My match model** | 69% | 0.199 |
| XGBoost, small trees | 70% | 0.201 |
| XGBoost, default settings | 68% | 0.233 |

The Brier score measures how far the predicted chances were from the results. Lower is better.

| Predicting points | Average miss per team |
|---|---|
| **My team model** | 9.0 points |
| XGBoost, small trees | 9.0 points |
| XGBoost, default settings | 9.7 points |
| Guessing the average score | 10.2 points |

## What I learned

- **Simple is hard to beat.** Elo and home field did as well as everything else I tried. I kept my model because it can react to missing players.
- **A great training score can be a bad sign.** Default XGBoost got 99.5% on games it had seen and 68% on new ones.
- **Check what the data means.** The data lists Wisconsin as the home team, even though the game is in Orlando. My first score model gave them extra points for it, so I built the team model to fix that.
- **More games helped.** Training on only Wisconsin and Oklahoma games missed by 9.5 points per team. Training on every team missed by 9.1 on the same games.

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

## Files

| File | What it does |
|---|---|
| `src/predict.py` | Predicts the Citrus Bowl winner and score |
| `src/what_if.py` | Predicts the game with different players missing |
| `src/train.py` | Trains the models and tests the match model |
| `src/try_xgboost.py` | Compares my models with XGBoost |
| `src/features.py` | Builds the numbers the models learn from |
| `src/starters.py` | Measures how much of each offense is missing |
| `src/likely_scores.py` | Finds real final scores close to the prediction |
| `src/clean_data.py` | Keeps FBS games, fixes dates and removes canceled games |
| `src/load_data.py` | Downloads and saves game results |

## Limits

- It can't see missing defenders or linemen, because the data has no tackles or blocks.
- For past games, a player with no passes, runs or targets counts as missing, even if he played.
- I enter missing players for upcoming games by hand.
- Scores may run high. When both teams allowed 20 points or fewer per game, the predicted total was about 2.5 points too high.
- The win chance still treats Wisconsin as the listed home team. Swapping the teams lowers it by about 2 points.
- It doesn't know about weather, coaching changes or injuries to players who still play.

Data comes from [cfbfastR](https://github.com/sportsdataverse/cfbfastR-data).