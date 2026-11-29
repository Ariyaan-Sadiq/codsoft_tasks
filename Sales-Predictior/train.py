"""Train and compare regression models for advertising -> sales prediction.

Run:  python train.py
Outputs: model.joblib, metrics.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).parent
FEATURES = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"
SEED = 42


def main():
    df = pd.read_csv(ROOT / "data" / "advertising.csv")
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        # TV x Radio synergy is well known in this dataset
        "Polynomial (deg 2) + Ridge": make_pipeline(
            PolynomialFeatures(2, include_bias=False),
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, model in models.items():
        cv_r2 = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "cv_r2_mean": float(cv_r2.mean()),
            "cv_r2_std": float(cv_r2.std()),
            "test_r2": float(r2_score(y_test, pred)),
            "test_mae": float(mean_absolute_error(y_test, pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        }
        print(f"{name:28s} CV R2={cv_r2.mean():.3f}  test R2={results[name]['test_r2']:.3f}  "
              f"MAE={results[name]['test_mae']:.3f}")

    # Select on cross-validation (not on the test set) to avoid leakage.
    best_name = max(results, key=lambda n: results[n]["cv_r2_mean"])
    print(f"\nBest by CV R2: {best_name}")

    # Refit the winner on all data for deployment.
    final = models[best_name]
    final.fit(X, y)

    joblib.dump(final, ROOT / "model.joblib")
    (ROOT / "metrics.json").write_text(
        json.dumps({"best_model": best_name, "results": results}, indent=2)
    )

    # Baseline linear coefficients (interpretability) for the app
    lin = LinearRegression().fit(X, y)
    coefs = dict(zip(FEATURES, map(float, lin.coef_)))
    print("Linear coefficients (sales units per 1 unit of spend):", coefs)


if __name__ == "__main__":
    main()
