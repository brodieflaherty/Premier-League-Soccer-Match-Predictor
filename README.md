# Premier League Match Predictor

Can a model built only from public match statistics predict Premier League results as well as the bookmakers?

This project builds a machine learning pipeline on **12 seasons of Premier League data (2014/15 to 2025/26, 4,560 matches)** to predict whether a match ends in a home win, a draw or an away win. Its yardstick is the betting market: Bet365's pre-match odds are turned into probabilities, and the model has to beat them on two seasons it has never seen.

> **Status:** in progress. Data cleaning and feature engineering are done. Model training and the comparison against the bookmaker benchmark come next.

## Why it's interesting

- **A tough, honest benchmark.** Bookmaker odds already price in team news, form and huge amounts of money. Comparing against the market (with its built-in margin removed) shows whether the model adds anything real, not just whether it beats a coin flip.
- **No peeking at the future.** Every feature is built only from matches played *before* kickoff. Rolling averages are shifted by one game, so a match never sees its own result. This kind of data leakage is one of the most common mistakes in sports prediction, and the pipeline is designed around avoiding it.
- **A proper held-out test.** The 2024/25 and 2025/26 seasons are set aside as the test set, so the model is judged the way it would be used: on future matches.
- **Checked at every step.** Each notebook uses `assert` statements to verify its own work, such as 380 matches per season, no missing core values, probabilities that sum to 1, and promoted teams counted correctly.

## What's been built so far

### 1. Combine seasons ([`notebooks/01_combine_seasons.ipynb`](notebooks/01_combine_seasons.ipynb))

Merges 12 season files from [football-data.co.uk](https://www.football-data.co.uk/) into one clean table.

- Labels each season by its starting year and validates that every season has exactly 380 matches.
- Finds the columns every season shares, since bookmakers and column names change over the years.
- Picks Bet365 as the benchmark after finding that Pinnacle (the sharper bookmaker) is missing odds for 170 matches in 2025/26, after its public API closed.
- Parses mixed date formats and confirms that the COVID-era gap between 2019/20 and 2020/21 is real.

**Output:** `data/processed/matches.csv` (4,560 matches, 20 columns)

### 2. Feature engineering ([`notebooks/02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb))

Turns post-match statistics into pre-match features describing how each team was playing going into every game.

- Splits each match into two rows, one from each team's point of view (9,120 team-match rows), so home and away games form one continuous history per team.
- Builds **5-game rolling form** for 13 stats: points, goals, shots, shots on target, corners, yellow cards and red cards, both for and against.
- Adds context features: how many matches a team has played this season, and whether it was **just promoted** (its form comes from an older season, so it may be stale).
- Adds **home-minus-away difference** features, giving the model the matchup directly.
- Converts Bet365 odds into implied probabilities and removes the bookmaker's margin (the overround, about 2% to 17%) so they sum to 1.

**Output:** `data/processed/features.csv` (4,560 matches, 43 model features, plus bookmaker probabilities kept as the benchmark and not as model inputs)

### 3. Modeling (next)

Train a first model on 2014/15 to 2023/24, then evaluate it on the held-out 2024/25 and 2025/26 seasons against the bookmaker probabilities.

## Skills shown

- **Python and pandas:** reshaping data (wide to long and back), grouped rolling windows, merges and datetime parsing
- **Feature engineering for time series:** leakage-safe features with `shift()` and rolling averages
- **Data validation:** assertions that check every transformation
- **Sports analytics and probability:** converting betting odds into fair probabilities and using the market as a baseline
- **Reproducible workflow:** numbered notebooks with clear inputs and outputs, and raw data kept separate from processed data

## Project structure

```
├── data/
│   ├── raw/             # One CSV per season from football-data.co.uk (2014/15 to 2025/26)
│   └── processed/
│       ├── matches.csv  # Output of notebook 01
│       └── features.csv # Output of notebook 02
├── notebooks/
│   ├── 01_combine_seasons.ipynb
│   └── 02_feature_engineering.ipynb
└── requirements.txt
```

## Running it yourself

You need Python 3.11 or newer.

```bash
git clone https://github.com/brodieflaherty/Premier-League-Soccer-Match-Predictor.git
cd Premier-League-Soccer-Match-Predictor

python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open the notebooks in VS Code or Jupyter, select the `.venv` kernel, and run them in order: `01` first, then `02`. Each notebook reads from and writes to `data/`, using paths relative to the `notebooks/` folder.

## Data

Match results, statistics and betting odds come from [football-data.co.uk](https://www.football-data.co.uk/englandm.php). The raw CSVs are included in `data/raw/` so the project runs without downloading anything.
