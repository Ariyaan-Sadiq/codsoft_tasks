"""
Train a credit-card fraud detector and save small artifacts for the Streamlit app.

Usage:
    python train.py --data data/creditcard.csv

Outputs (small enough for GitHub):
    models/fraud_model.joblib        fitted pipeline (scaler + classifier)
    models/metrics.json              comparison table, chosen model, threshold, test metrics, PR curve
    assets/sample_transactions.csv   demo rows taken from the TEST split only

Design notes:
  * Split order:  train/test (80/20, stratified)  ->  inner train/validation (75/25) of the TRAIN part.
  * Resampling (SMOTE / undersampling) lives INSIDE an imblearn Pipeline, so it is applied only when
    fitting and never touches validation or test data.
  * Model selection and threshold tuning use the validation split. The test split is used once, at the end.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline
    from imblearn.under_sampling import RandomUnderSampler
    HAVE_IMBLEARN = True
except ImportError:  # keeps the script usable, but the user should install imbalanced-learn
    from sklearn.pipeline import Pipeline
    HAVE_IMBLEARN = False

SEED = 42
TARGET = "Class"
SCALE_COLS = ["Time", "Amount"]  # V1..V28 are already PCA outputs


def make_pipeline(model_name: str, strategy: str) -> Pipeline:
    pre = ColumnTransformer([("scale", StandardScaler(), SCALE_COLS)], remainder="passthrough",
                            verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    cw = "balanced" if strategy == "class_weight" else None

    if model_name == "logreg":
        clf = LogisticRegression(max_iter=1000, class_weight=cw, random_state=SEED)
    else:
        # Kept deliberately small so the saved model stays well under GitHub's limits.
        clf = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=5,
                                     class_weight=cw, n_jobs=-1, random_state=SEED)

    steps = [("pre", pre)]
    if strategy == "smote":
        steps.append(("resample", SMOTE(random_state=SEED)))
    elif strategy == "undersample":
        steps.append(("resample", RandomUnderSampler(random_state=SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def best_threshold(y_true, proba):
    """Threshold that maximises F1 on the validation set."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.nanargmax(f1))
    return float(t[i])


def scores(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    return {
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/creditcard.csv")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(parents=True, exist_ok=True)

    if not HAVE_IMBLEARN:
        warnings.warn("imbalanced-learn is not installed: SMOTE and undersampling will be SKIPPED. "
                      "Run `pip install -r requirements.txt`.")

    # ---- 1. load + inspect -------------------------------------------------------------------
    df = pd.read_csv(args.data)
    df = df.drop_duplicates().reset_index(drop=True)
    assert TARGET in df.columns, f"'{TARGET}' column not found"
    X, y = df.drop(columns=[TARGET]), df[TARGET].astype(int)
    print(f"Rows: {len(df):,} | fraud: {int(y.sum()):,} ({y.mean():.4%})")

    # ---- 2. split ----------------------------------------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr,
                                                  random_state=SEED)
    print(f"fit {len(X_fit):,} | validation {len(X_val):,} | test {len(X_te):,}")

    # ---- 3. compare models x imbalance strategies -------------------------------------------
    strategies = ["none", "class_weight"] + (["smote", "undersample"] if HAVE_IMBLEARN else [])
    results, fitted = [], {}
    for model_name in ["logreg", "rf"]:
        for strat in strategies:
            t0 = time.time()
            pipe = make_pipeline(model_name, strat).fit(X_fit, y_fit)
            proba = pipe.predict_proba(X_val)[:, 1]
            thr = best_threshold(y_val, proba)
            row = {"model": model_name, "strategy": strat, "threshold": thr,
                   **scores(y_val, proba, thr), "seconds": round(time.time() - t0, 1)}
            results.append(row)
            fitted[(model_name, strat)] = pipe
            print(f"{model_name:7s} {strat:12s} PR-AUC={row['pr_auc']:.3f} F1={row['f1']:.3f} "
                  f"P={row['precision']:.3f} R={row['recall']:.3f} thr={thr:.3f} ({row['seconds']}s)")

    # ---- 4. pick the best on validation PR-AUC (ties broken by F1) --------------------------
    best = max(results, key=lambda r: (round(r["pr_auc"], 4), r["f1"]))
    pipe, thr = fitted[(best["model"], best["strategy"])], best["threshold"]
    print(f"\nBest: {best['model']} + {best['strategy']} (threshold {thr:.3f})")

    # ---- 5. final, one-time evaluation on the untouched test set ----------------------------
    proba_te = pipe.predict_proba(X_te)[:, 1]
    test = scores(y_te, proba_te, thr)
    tn, fp, fn, tp = confusion_matrix(y_te, (proba_te >= thr).astype(int)).ravel()
    print("TEST:", {k: round(v, 4) for k, v in test.items()}, f"| TN={tn} FP={fp} FN={fn} TP={tp}")

    p, r, t = precision_recall_curve(y_te, proba_te)
    idx = np.linspace(0, len(t) - 1, min(300, len(t))).astype(int)  # downsample for JSON size
    metrics = {
        "dataset": {"rows": int(len(df)), "fraud": int(y.sum()), "fraud_rate": float(y.mean()),
                    "test_rows": int(len(y_te)), "test_fraud": int(y_te.sum())},
        "comparison": results,
        "chosen": {"model": best["model"], "strategy": best["strategy"], "threshold": thr},
        "test": test,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "pr_curve": {"precision": p[idx].round(4).tolist(), "recall": r[idx].round(4).tolist(),
                     "threshold": t[idx].round(5).tolist()},
        "feature_columns": list(X.columns),
        "versions": {"sklearn": __import__("sklearn").__version__},
    }
    if best["model"] == "rf":
        imp = pd.Series(pipe.named_steps["clf"].feature_importances_,
                        index=pipe.named_steps["pre"].get_feature_names_out()).nlargest(10)
        metrics["feature_importance"] = imp.round(4).to_dict()

    # ---- 6. save small artifacts -------------------------------------------------------------
    joblib.dump(pipe, out / "models" / "fraud_model.joblib", compress=3)
    (out / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Demo rows come from the TEST split: all test frauds + a random slice of genuine ones.
    te = X_te.copy(); te[TARGET] = y_te.values
    demo = pd.concat([te[te[TARGET] == 1], te[te[TARGET] == 0].sample(400, random_state=SEED)])
    demo.sample(frac=1, random_state=SEED).to_csv(out / "assets" / "sample_transactions.csv", index=False)

    size = (out / "models" / "fraud_model.joblib").stat().st_size / 1e6
    print(f"Saved model ({size:.1f} MB), metrics.json, sample_transactions.csv")


if __name__ == "__main__":
    main()
