"""Train movie-rating regressors and save the best one.

Usage:
    python train.py --data data/IMDb\ Movies\ India.csv
    python train.py --data data/IMDb\ Movies\ India.csv --use-votes   # see note below

Votes only exist AFTER a film is released, so by default they are NOT used
(otherwise the app couldn't predict the rating of an unreleased movie).
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

from features import CAT_COLS, GENRE_COL, NUM_COLS, TARGET, clean_raw, genre_tokenizer


def make_preprocessor(num_cols):
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), num_cols),
            # Cross-fitted target encoding: no leakage of a row's own rating.
            ("cat", TargetEncoder(target_type="continuous", smooth="auto",
                                  cv=KFold(5, shuffle=True, random_state=42)), CAT_COLS),
            ("genre", CountVectorizer(tokenizer=genre_tokenizer, lowercase=False,
                                      binary=True, token_pattern=None), GENRE_COL),
        ],
        sparse_threshold=0.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to the Kaggle CSV")
    ap.add_argument("--out", default="model", help="output directory")
    ap.add_argument("--use-votes", action="store_true")
    args = ap.parse_args()

    raw = pd.read_csv(args.data, encoding="latin-1")
    df = clean_raw(raw)
    num_cols = NUM_COLS + (["Votes"] if args.use_votes else [])
    print(f"Rows after cleaning: {len(df):,}")

    X = df[num_cols + CAT_COLS + [GENRE_COL]]
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Ridge": Ridge(alpha=5.0),
        "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                              n_jobs=-1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42),
    }

    cv = KFold(5, shuffle=True, random_state=42)
    results, fitted = {}, {}
    for name, est in models.items():
        pipe = Pipeline([("prep", make_preprocessor(num_cols)), ("model", est)])
        cv_rmse = -cross_val_score(pipe, X_tr, y_tr, cv=cv,
                                   scoring="neg_root_mean_squared_error").mean()
        pipe.fit(X_tr, y_tr)
        pred = np.clip(pipe.predict(X_te), 1, 10)
        results[name] = {
            "cv_rmse": round(float(cv_rmse), 4),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 4),
            "test_mae": round(float(mean_absolute_error(y_te, pred)), 4),
            "test_r2": round(float(r2_score(y_te, pred)), 4),
        }
        fitted[name] = pipe
        print(f"{name:22s} {results[name]}")

    best = min(results, key=lambda k: results[k]["cv_rmse"])   # choose on CV, not on test
    print(f"\nBest model (by CV RMSE): {best}")

    # Refit the winner on ALL data for deployment.
    final = Pipeline([("prep", make_preprocessor(num_cols)), ("model", models[best])])
    final.fit(X, y)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    joblib.dump(final, out / "model.joblib", compress=3)

    top = lambda s, n: s[s != "Unknown"].value_counts().head(n).index.tolist()
    all_actors = pd.concat([df["Actor 1"], df["Actor 2"], df["Actor 3"]])
    meta = {
        "best_model": best,
        "uses_votes": args.use_votes,
        "metrics": results,
        "baseline_rmse": round(float(np.sqrt(mean_squared_error(y_te, np.full(len(y_te), y_tr.mean())))), 4),
        "genres": sorted({g for s in df[GENRE_COL] for g in genre_tokenizer(s)} - {"Unknown"}),
        "directors": top(df["Director"], 1500),
        "actors": top(all_actors, 2500),
        "year_min": int(df["Year"].min()),
        "year_max": int(df["Year"].max()),
        "duration_median": int(df["Duration"].median()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {out/'model.joblib'} and {out/'meta.json'}")


if __name__ == "__main__":
    main()
