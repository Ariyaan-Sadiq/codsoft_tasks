"""Shared cleaning / feature code. Imported by both train.py and app.py so the
pickled model can be loaded anywhere (the tokenizer must be importable)."""
import re

import numpy as np
import pandas as pd

CAT_COLS = ["Director", "Actor 1", "Actor 2", "Actor 3"]
NUM_COLS = ["Year", "Duration"]
GENRE_COL = "Genre"
TARGET = "Rating"


def genre_tokenizer(text: str):
    """'Action, Drama' -> ['Action', 'Drama'] (module-level so joblib can pickle it)."""
    return [g.strip() for g in str(text).split(",") if g.strip()]


def _to_int(series: pd.Series, pattern: str) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.extract(pattern)[0], errors="coerce")


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw Kaggle 'IMDb India Movies' CSV into a tidy frame."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    df["Year"] = _to_int(df["Year"], r"(\d{4})")            # '(2019)' -> 2019
    df["Duration"] = _to_int(df["Duration"], r"(\d+)")      # '109 min' -> 109
    if "Votes" in df.columns:                               # '1,234' -> 1234; '$5.16M' -> NaN
        votes = df["Votes"].astype(str).str.replace(",", "", regex=False)
        df["Votes"] = pd.to_numeric(votes, errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    for c in CAT_COLS + [GENRE_COL]:
        df[c] = df[c].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    df = df.dropna(subset=[TARGET, "Year"])                 # need a label and a year
    df = df.drop_duplicates(subset=["Name", "Year", "Director"]) if "Name" in df else df
    return df.reset_index(drop=True)


def build_input_frame(genres, director, actors, year, duration) -> pd.DataFrame:
    """One-row frame in the exact shape the model expects (used by the app)."""
    a = (list(actors) + ["Unknown"] * 3)[:3]
    return pd.DataFrame(
        [{
            "Year": year,
            "Duration": duration,
            "Genre": ", ".join(genres) if genres else "Unknown",
            "Director": director or "Unknown",
            "Actor 1": a[0] or "Unknown",
            "Actor 2": a[1] or "Unknown",
            "Actor 3": a[2] or "Unknown",
        }]
    )
