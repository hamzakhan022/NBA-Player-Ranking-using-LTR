# NBA Player Ranking System

An NBA player ranking system using LightGBM machine learning to evaluate and rank players based on scoring, defense, and playmaking abilities.

## Features

- **Advanced Feature Engineering**: Per-36-minute statistics, efficiency metrics, and composite scoring
- **Machine Learning Ranking**: LightGBM-based pairwise ranking model
- **Multi-Category Analysis**: Separate rankings for scoring, defense, and playmaking
- **Position-Based Filtering**: Query top players by specific positions
- **Automated Reporting**: Exports top player rankings to CSV files

## Requirements

```bash
pip install pandas numpy scikit-learn lightgbm
```

## Usage

Run the main script to generate player rankings:

```bash
python main.py
```

The script will:
1. Load NBA player statistics from `2023_nba_player_stats.csv`
2. Engineer advanced features (per-36 stats, efficiency ratios)
3. Train LightGBM ranking models for each category
4. Export top 25 players for each ranking to the `data/` folder
5. Generate position-specific rankings (e.g., top playmaking PGs)

## Output Files

- `data/top25_scoring_ranking.csv` - Top 25 scorers
- `data/top25_defense_ranking.csv` - Top 25 defenders
- `data/top25_playmaking_ranking.csv` - Top 25 playmakers
- `data/top10_playmaking_PGs.csv` - Top 10 playmaking point guards
- `data/top10_defense_PFs.csv` - Top 10 defensive power forwards

## Project Structure

```
├── main.py                          # Main ranking script
├── 2023_nba_player_stats.csv        # NBA player statistics
├── data/                            # Output rankings
└── README.md                        # This file
```

## How It Works

1. **Data Loading**: Imports NBA player statistics
2. **Feature Engineering**: Calculates per-36 minutes stats, shooting percentages, and assist-to-turnover ratios
3. **Ranking Queries**: Defines custom weights for scoring, defense, and playmaking features
4. **Pairwise Training**: Creates player pairs and trains LightGBM ranker to learn player comparisons
5. **Prediction & Export**: Ranks all players and exports results

## Customization

Modify the `queries` dictionary in `main.py` to customize:
- Features used for each ranking category
- Feature weights (importance)
- Negative features (where lower is better)

## Author

Developed for basketball analytics and data-driven player evaluation.
