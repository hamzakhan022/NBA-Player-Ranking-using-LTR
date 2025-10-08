import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
import lightgbm as lgb
import logging
import os
# Setup logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

# Suppress LightGBM warnings and info messages
warnings.filterwarnings("ignore", category=UserWarning)

# ensure 'data' folder exists
os.makedirs("data", exist_ok=True)

# Load data
df = pd.read_csv("2023_nba_player_stats.csv")

# --- Feature engineering: per-36 rates and efficiency ---
counting = ["PTS","FGM","FGA","3PM","3PA","FTM","FTA","OREB","DREB","REB","AST","STL","BLK","TOV"]
df["Min"] = df["Min"].replace(0, np.nan)  # avoid div by zero
for col in counting:
    df[f"{col}_per36"] = (df[col] / df["Min"]) * 36

# Efficiency already exists: FG%, 3P%, FT%
# Clean percentage columns to numeric (they might be objects)
for pcol in ["FG%","3P%","FT%"]:
    df[pcol] = pd.to_numeric(df[pcol], errors="coerce")

# Safety: fill remaining NaNs with 0 for engineered features
eng_cols = [c for c in df.columns if c.endswith("_per36")] + ["FG%","3P%","FT%"]
df[eng_cols] = df[eng_cols].fillna(0.0)

# AST/TOV ratio (handle zeros)
df["AST_TOV"] = df["AST"] / df["TOV"].replace(0, np.nan)
df["AST_TOV"] = df["AST_TOV"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

# --- Define queries (coach "requirements") and their feature weightings ---
queries = {
    "scoring": {
        "features": ["PTS_per36","FGA_per36","3PM_per36","FTA_per36","FG%","3P%"],
        "weights":  [0.35,          0.15,        0.15,        0.15,      0.10,  0.10],
        "negatives": []  # features where lower is better
    },
    "defense": {
        "features": ["REB_per36","OREB_per36","DREB_per36","STL_per36","BLK_per36","PF"],
        "weights":  [0.22,         0.12,         0.12,        0.22,       0.22,    0.10],
        "negatives": ["PF"]  # fewer fouls preferred
    },
    "playmaking": {
        "features": ["AST_per36","AST_TOV","3P%","PTS_per36","TOV_per36"],
        "weights":  [0.35,        0.25,     0.10, 0.15,       0.15],
        "negatives": ["TOV_per36"]
    }
}

# Ensure all features exist
for q, spec in queries.items():
    for f in spec["features"]:
        if f not in df.columns:
            raise ValueError(f"Missing feature for query '{q}': {f}")

# --- Helper: build pairwise dataset for a given query ---
def build_pairwise(df_features, composite, n_pairs=6000, random_state=42):
    rng = np.random.default_rng(random_state)
    n = len(df_features)
    idx_i = rng.integers(0, n, size=n_pairs)
    idx_j = rng.integers(0, n, size=n_pairs)
    # avoid i == j
    mask = idx_i != idx_j
    idx_i, idx_j = idx_i[mask], idx_j[mask]
    Xi = df_features[idx_i]
    Xj = df_features[idx_j]
    # Feature differences (i - j)
    X = Xi - Xj
    y = (composite[idx_i] > composite[idx_j]).astype(int)
    return X, y

models = {}
scalers = {}
rank_tables = {}

for qname, spec in queries.items():
    feats = spec["features"]
    wts = np.array(spec["weights"], dtype=float)
    negs = set(spec["negatives"])

    X_raw = df[feats].copy()
    # Invert negatives so that "higher is better" for composite
    for f in feats:
        if f in negs:
            X_raw[f] = -X_raw[f]

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_raw.values)

    # Composite relevance (for synthetic labels)
    composite = (X_std * wts).sum(axis=1)

    # Build pairwise dataset
    X_pairs, y_pairs = build_pairwise(X_std, composite, n_pairs=8000, random_state=123 + hash(qname) % 1000)
    X_pairs_df = pd.DataFrame(X_pairs, columns=feats)
    group = [len(X_pairs)]  # single group for all pairs

    # Train LGBMRanker
    ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=100, random_state=42, verbose=-1)
    ranker.fit(X_pairs_df, y_pairs, group=group)

    models[qname] = ranker
    scalers[qname] = scaler

    # Inference: produce ranking scores
    X_std_df = pd.DataFrame(X_std, columns=feats)
    scores = ranker.predict(X_std_df)
    df_rank = df[["PName","POS","Team","Age","GP","Min","PTS","AST","REB","STL","BLK","FG%","3P%","FT%"]].copy()
    df_rank[f"{qname}_score"] = scores
    df_rank = df_rank.sort_values(f"{qname}_score", ascending=False).reset_index(drop=True)

    # Save top 25 to CSV in local 'data' folder
    out_path = f"data/top25_{qname}_ranking.csv"
    df_rank.head(25).to_csv(out_path, index=False)
    rank_tables[qname] = (df_rank, out_path)

# Display top-10 for each scenario using logging
for qname in queries.keys():
    df_rank, path = rank_tables[qname]
    logging.info(f"\nTop 15 players for '{qname}' requirement:")
    logging.info(df_rank.head(15).to_string(index=False))

# Also provide a simple function to rank dynamically for a chosen query and optional position filter
def rank_players(query="scoring", pos=None, top_n=15):
    qname = query
    feats = queries[qname]["features"]
    negs = set(queries[qname]["negatives"])
    scaler = scalers[qname]
    ranker = models[qname]

    X_raw = df[feats].copy()
    for f in feats:
        if f in negs:
            X_raw[f] = -X_raw[f]
    X_std = scaler.transform(X_raw.values)
    X_std_df = pd.DataFrame(X_std, columns=feats)

    scores = ranker.predict(X_std_df)
    res = df.copy()
    res[f"{qname}_score"] = scores

    if pos is not None:
        res = res[res["POS"].str.upper() == pos.upper()]

    cols = ["PName","POS","Team","Age","GP","Min","PTS","AST","REB","STL","BLK","FG%","3P%","FT%", f"{qname}_score"]
    res = res[cols].sort_values(f"{qname}_score", ascending=False).head(top_n).reset_index(drop=True)
    return res

# Create and show examples: top 10 PGs for playmaking & top 10 bigs (PF/C) for defense
top_playmaking_pgs = rank_players("playmaking", pos="PG", top_n=10)
top_defense_pfs = rank_players("defense", pos="PF", top_n=10)

logging.info("\nTop 10 PGs for playmaking:")
logging.info(top_playmaking_pgs.to_string(index=False))
logging.info("\nTop 10 PFs for defense:")
logging.info(top_defense_pfs.to_string(index=False))

# Save these as CSVs as well
top_playmaking_pgs.to_csv("data/top10_playmaking_PGs.csv", index=False)
top_defense_pfs.to_csv("data/top10_defense_PFs.csv", index=False)

