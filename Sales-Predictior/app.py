import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
FEATURES = ["TV", "Radio", "Newspaper"]

st.set_page_config(page_title="Sales Predictor", page_icon="📈", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "advertising.csv")


@st.cache_data
def load_metrics():
    return json.loads((ROOT / "metrics.json").read_text())


model = load_model()
df = load_data()
metrics = load_metrics()
best = metrics["best_model"]
best_m = metrics["results"][best]

st.title("📈 Sales Prediction from Advertising Spend")
st.caption(
    "Enter advertising budgets (in thousands of dollars) and get the expected sales "
    "(in thousands of units)."
)

tab_predict, tab_explore, tab_model = st.tabs(["Predict", "Explore data", "Model performance"])

# ---------------------------------------------------------------- Predict
with tab_predict:
    left, right = st.columns([1, 1.2])

    with left:
        st.subheader("Advertising budget")
        ranges = {c: (float(df[c].min()), float(df[c].max())) for c in FEATURES}
        tv = st.slider("TV", *ranges["TV"], float(df["TV"].median()), step=0.5)
        radio = st.slider("Radio", *ranges["Radio"], float(df["Radio"].median()), step=0.5)
        news = st.slider("Newspaper", *ranges["Newspaper"], float(df["Newspaper"].median()), step=0.5)

        X_new = pd.DataFrame([[tv, radio, news]], columns=FEATURES)
        pred = float(model.predict(X_new)[0])
        mae = best_m["test_mae"]

        st.metric("Predicted sales", f"{pred:,.2f}", help="Thousands of units")
        st.caption(f"Typical error on unseen data: ±{mae:.2f} (mean absolute error).")

    with right:
        st.subheader("How each channel affects sales")
        st.caption("Vary one channel while holding the other two at your chosen values.")
        curves = {}
        for col, val in zip(FEATURES, [tv, radio, news]):
            grid = pd.DataFrame(
                {c: [v] * 50 for c, v in zip(FEATURES, [tv, radio, news])}
            )
            grid[col] = pd.Series(
                [ranges[col][0] + i * (ranges[col][1] - ranges[col][0]) / 49 for i in range(50)]
            )
            sweep = model.predict(grid[FEATURES])
            curves[col] = pd.Series(sweep, index=grid[col].round(1))
        pick = st.radio("Channel", FEATURES, horizontal=True)
        st.line_chart(curves[pick], x_label=f"{pick} spend", y_label="Predicted sales")

    st.divider()
    st.subheader("Budget comparison")
    st.caption("Compare two budget scenarios with the same total spend.")
    total = tv + radio + news
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Your budget**")
        st.write(f"TV {tv:.1f} · Radio {radio:.1f} · Newspaper {news:.1f}")
        st.write(f"Total: {total:.1f} → sales **{pred:.2f}**")
    with c2:
        # Simple grid search over reallocations within observed ranges
        best_alloc, best_sales = None, -1
        step = 5.0
        cands = []
        t = ranges["TV"][0]
        while t <= ranges["TV"][1]:
            r = ranges["Radio"][0]
            while r <= ranges["Radio"][1]:
                n = total - t - r
                if ranges["Newspaper"][0] <= n <= ranges["Newspaper"][1]:
                    cands.append((t, r, n))
                r += step
            t += step
        if cands:  # one batched prediction instead of one call per candidate
            grid_df = pd.DataFrame(cands, columns=FEATURES)
            scores = model.predict(grid_df)
            i = int(scores.argmax())
            best_alloc, best_sales = cands[i], float(scores[i])
        st.write("**Suggested reallocation (same total)**")
        if best_alloc:
            st.write(
                f"TV {best_alloc[0]:.1f} · Radio {best_alloc[1]:.1f} · Newspaper {best_alloc[2]:.1f}"
            )
            st.write(f"Total: {total:.1f} → sales **{best_sales:.2f}** "
                     f"({best_sales - pred:+.2f})")
        else:
            st.write("No feasible reallocation within the observed spend ranges.")

# ---------------------------------------------------------------- Explore
with tab_explore:
    st.subheader("Dataset")
    st.dataframe(df, use_container_width=True, height=250)
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Summary statistics**")
        st.dataframe(df.describe().round(2))
    with c2:
        st.write("**Correlation with Sales**")
        st.bar_chart(df.corr()["Sales"].drop("Sales"))
    ch = st.selectbox("Scatter: Sales vs.", FEATURES)
    st.scatter_chart(df, x=ch, y="Sales")

# ---------------------------------------------------------------- Model
with tab_model:
    st.subheader(f"Selected model: {best}")
    st.caption("Chosen by 5-fold cross-validated R² on the training split, then refit on all data.")
    rows = pd.DataFrame(metrics["results"]).T.rename(
        columns={
            "cv_r2_mean": "CV R²",
            "cv_r2_std": "CV R² std",
            "test_r2": "Test R²",
            "test_mae": "Test MAE",
            "test_rmse": "Test RMSE",
        }
    )
    st.dataframe(rows.round(3), use_container_width=True)
    st.info(
        "Tree-based models cannot predict beyond the range of spend seen in training, "
        "so sliders are limited to the observed ranges. Predictions are associations "
        "from historical data, not guaranteed causal effects."
    )
