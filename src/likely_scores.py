import numpy as np

def likely_scores(finished, home_guess, away_guess, spread=3):
    counts = {}
    for home, away in zip(finished["home_points"], finished["away_points"]):
        for score in [(int(home), int(away)), (int(away), int(home))]:
            counts[score] = counts.get(score, 0) + 1

    rankings = {}
    for (home, away), count in counts.items():
        distance = (home - home_guess) ** 2 + (away - away_guess) ** 2
        rankings[(home, away)] = count * np.exp(-distance / (2 * spread ** 2))

    return sorted(rankings, key=rankings.get, reverse=True)