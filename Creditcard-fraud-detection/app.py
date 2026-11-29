"""Streamlit app: credit-card fraud detection demo. Needs NO raw dataset, only the saved model."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "fraud_model.joblib")


@st.cache_data
def load_metrics():
    return json.loads((ROOT / "models" / "metrics.json").read_text())


@st.cache_data
def load_samples():
    return pd.read_csv(ROOT / "assets" / "sample_transactions.csv")


try:
    model, M, samples = load_model(), load_metrics(), load_samples()
except FileNotFoundError:
    st.error("Model files not found. Run `python train.py --data data/creditcard.csv` first, "
             "then commit the `models/` and `assets/` folders.")
    st.stop()

FEATURES = M["feature_columns"]
chosen = M["chosen"]

st.title("💳 Credit Card Fraud Detector")
st.caption(f"Model: **{chosen['model']}** with **{chosen['strategy']}** imbalance handling "
           f"· trained on {M['dataset']['rows']:,} transactions "
           f"({M['dataset']['fraud_rate']:.3%} fraud)")

tab_pred, tab_perf, tab_about = st.tabs(["🔍 Check transactions", "📊 Model performance", "ℹ️ About"])

# ------------------------------------------------------------------ predict
with tab_pred:
    thr = st.slider("Decision threshold (flag as fraud if probability ≥ threshold)", 0.01, 0.99,
                    float(np.clip(chosen["threshold"], 0.01, 0.99)), 0.01,
                    help="Lower = catch more fraud but more false alarms. Higher = fewer false alarms but more missed fraud.")
    pc = M["pr_curve"]
    t_arr = np.array(pc["threshold"])
    if len(t_arr):
        j = int(np.argmin(np.abs(t_arr - thr)))
        c1, c2 = st.columns(2)
        c1.metric("Approx. precision at this threshold (test set)", f"{pc['precision'][j]:.1%}")
        c2.metric("Approx. recall at this threshold (test set)", f"{pc['recall'][j]:.1%}")

    source = st.radio("Input", ["Sample transactions", "Upload CSV"], horizontal=True)
    if source == "Sample transactions":
        st.write("Demo rows come from the held-out **test** split (the model never trained on them).")
        data = samples
    else:
        up = st.file_uploader("CSV with columns: " + ", ".join(FEATURES[:4]) + ", … (same as Kaggle file)",
                              type="csv")
        data = pd.read_csv(up) if up else None

    if data is not None:
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            work = data.copy()
            work["fraud_probability"] = model.predict_proba(work[FEATURES])[:, 1]
            work["prediction"] = np.where(work["fraud_probability"] >= thr, "FRAUD", "genuine")
            n_flag = int((work["prediction"] == "FRAUD").sum())
            st.subheader(f"{n_flag} of {len(work)} transactions flagged as fraud")

            show = ["Time", "Amount", "fraud_probability", "prediction"]
            if "Class" in work.columns:
                work["actual"] = np.where(work["Class"] == 1, "FRAUD", "genuine")
                show.append("actual")
            view = work[show].sort_values("fraud_probability", ascending=False)
            st.dataframe(view.style.format({"fraud_probability": "{:.3f}"}), width="stretch",
                         height=380)
            st.download_button("Download results", work.to_csv(index=False), "predictions.csv", "text/csv")

# ------------------------------------------------------------------ performance
with tab_perf:
    t = M["test"]
    st.subheader("Final test-set results")
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [("Precision", "precision"), ("Recall", "recall"),
                                        ("F1-score", "f1"), ("PR-AUC", "pr_auc"), ("ROC-AUC", "roc_auc")]):
        col.metric(label, f"{t[key]:.3f}")
    st.caption("Accuracy is deliberately not shown: with ~0.17% fraud, predicting 'genuine' every time "
               "scores ~99.8%. Precision, recall, F1 and PR-AUC are the meaningful metrics here.")

    left, right = st.columns(2)
    with left:
        cm = M["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(4, 3.4))
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > mat.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Genuine", "Fraud"]); ax.set_yticks([0, 1], ["Genuine", "Fraud"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (test)")
        st.pyplot(fig)
    with right:
        fig, ax = plt.subplots(figsize=(4, 3.4))
        ax.plot(pc["recall"], pc["precision"])
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curve (test)")
        ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.01); ax.grid(alpha=.3)
        st.pyplot(fig)

    st.subheader("Model & imbalance-strategy comparison (validation set)")
    comp = pd.DataFrame(M["comparison"]).drop(columns=["seconds"])
    st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns if c not in ("model", "strategy")})
                 .highlight_max(subset=["pr_auc", "f1"], color="#d4edda"), width="stretch")

    if "feature_importance" in M:
        st.subheader("Top features")
        st.bar_chart(pd.Series(M["feature_importance"]))

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown("""
**Pipeline**
1. Remove duplicate rows; stratified 80/20 train/test split (+ validation split inside train).
2. Scale `Time` and `Amount` (fitted on training data only); `V1–V28` are already PCA components.
3. Handle class imbalance by comparing: no handling, class weights, SMOTE oversampling, random undersampling.
   Resampling happens only on training data, inside the pipeline.
4. Compare Logistic Regression and Random Forest; pick the best by validation PR-AUC and tune the decision
   threshold on validation data.
5. Report the final metrics once on the untouched test set.

**Dataset:** [Credit Card Fraud Detection (Kaggle / ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
The raw data is not stored in this repo; only the trained model is.
""")
