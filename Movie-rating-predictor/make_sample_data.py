"""Generate a SYNTHETIC CSV with the same schema/messiness as the Kaggle
'IMDb Movies India' file. For smoke-testing only; real results need the real data."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
N = 6000
genres = ["Drama", "Action", "Comedy", "Romance", "Thriller", "Crime", "Horror", "Family"]
dirs = [f"Director {i}" for i in range(400)]
acts = [f"Actor {i}" for i in range(800)]
d_eff = dict(zip(dirs, rng.normal(0, 0.7, len(dirs))))
a_eff = dict(zip(acts, rng.normal(0, 0.4, len(acts))))
g_eff = dict(zip(genres, rng.normal(0, 0.3, len(genres))))

rows = []
for i in range(N):
    g = list(rng.choice(genres, rng.integers(1, 4), replace=False))
    d = rng.choice(dirs); a = list(rng.choice(acts, 3, replace=False))
    year = int(rng.integers(1950, 2022)); dur = int(rng.normal(135, 25))
    r = 5.8 + d_eff[d] + sum(a_eff[x] for x in a) / 3 + np.mean([g_eff[x] for x in g]) + rng.normal(0, 0.6)
    rows.append({
        "Name": f"Movie {i}", "Year": f"({year})", "Duration": f"{dur} min",
        "Genre": ", ".join(g), "Rating": round(float(np.clip(r, 1.5, 9.8)), 1),
        "Votes": f"{int(rng.integers(5, 50000)):,}", "Director": d,
        "Actor 1": a[0], "Actor 2": a[1], "Actor 3": a[2],
    })
df = pd.DataFrame(rows)
# inject real-world mess: missing values, junk votes
for c in ["Duration", "Rating", "Actor 3", "Genre", "Director"]:
    df.loc[rng.choice(N, 300, replace=False), c] = np.nan
df.loc[rng.choice(N, 40, replace=False), "Votes"] = "$5.16M"
df.to_csv("sample_synthetic.csv", index=False, encoding="latin-1")
print("wrote sample_synthetic.csv", df.shape)
