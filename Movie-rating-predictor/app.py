import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

from features import build_input_frame  # noqa: F401  (also makes genre_tokenizer importable for joblib)

st.set_page_config(page_title="Movie Rating Predictor", page_icon="🎬", layout="centered")

MODEL_DIR = Path(__file__).parent / "model"
OTHER = "(Other / unknown)"


@st.cache_resource
def load():
    model = joblib.load(MODEL_DIR / "model.joblib")
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    return model, meta


try:
    model, meta = load()
except FileNotFoundError:
    st.error("Model not found. Run `python train.py --data <csv>` first.")
    st.stop()

st.title("🎬 Movie Rating Predictor")
st.caption("Predicts the IMDb rating (1-10) of an Indian movie from its genre, "
           "director, cast, year and runtime.")

col1, col2 = st.columns(2)
with col1:
    genres = st.multiselect("Genre(s)", meta["genres"], default=meta["genres"][:1])
    director = st.selectbox("Director", [OTHER] + meta["directors"])
    year = st.slider("Release year", meta["year_min"], meta["year_max"] + 2,
                     min(meta["year_max"], 2022))
with col2:
    a1 = st.selectbox("Actor 1 (lead)", [OTHER] + meta["actors"])
    a2 = st.selectbox("Actor 2", [OTHER] + meta["actors"])
    a3 = st.selectbox("Actor 3", [OTHER] + meta["actors"])
    duration = st.slider("Duration (minutes)", 60, 240, meta["duration_median"])

if st.button("Predict rating", type="primary"):
    pick = lambda v: "Unknown" if v == OTHER else v
    X = build_input_frame(genres, pick(director), [pick(a1), pick(a2), pick(a3)],
                          year, duration)
    pred = float(np.clip(model.predict(X)[0], 1, 10))
    mae = meta["metrics"][meta["best_model"]]["test_mae"]
    st.metric("Predicted rating", f"{pred:.1f} / 10")
    st.progress(pred / 10)
    st.caption(f"Typical error on held-out movies: about ±{mae:.2f} rating points.")

with st.expander("About the model"):
    st.write(f"**Best model:** {meta['best_model']}")
    st.table({k: v for k, v in meta["metrics"].items()})
    st.write(f"Baseline RMSE (always predict the mean): {meta['baseline_rmse']}")
    st.write("Directors and actors are encoded by their historical average rating "
             "(cross-fitted target encoding). Unknown names fall back to the overall average.")
