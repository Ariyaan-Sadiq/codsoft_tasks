# Movie Rating Predictor

Regression model that predicts a movie's IMDb rating from genre, director, three lead actors, year and duration, served through Streamlit.
Dataset: https://www.kaggle.com/datasets/adrianmcmahon/imdb-india-movies

**Live App:** [https://codsofttasks-uqnfftg8ksdx6eiazwuvmg.streamlit.app/](https://codsofttasks-uqnfftg8ksdx6eiazwuvmg.streamlit.app/)

## Run it
```bash
pip install -r requirements.txt
mkdir data   # put the Kaggle CSV here (e.g. "IMDb Movies India.csv")
python train.py --data "data/IMDb Movies India.csv"   # writes model/model.joblib + model/meta.json
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repo **including the `model/` folder** (the CSV is not needed).
2. share.streamlit.io -> New app -> pick the repo, main file `app.py`.

## How it works
- `features.py` - cleaning ("(2019)" -> 2019, "109 min" -> 109, junk votes -> NaN, missing -> "Unknown") and input builder.
- `train.py` - ColumnTransformer: scaled numerics + **cross-fitted target encoding** for director/actors (no leakage) + multi-hot genres. Compares Ridge, RandomForest and HistGradientBoosting by 5-fold CV RMSE, reports test RMSE/MAE/R2 against a mean-baseline, refits the winner on all data.
- `Votes` is excluded by default because it doesn't exist before release. Add `--use-votes` for a stronger (but not forward-looking) model.
- `make_sample_data.py` - synthetic file in the same schema, for smoke tests only.

## Ideas to improve
Per-actor "career average" features, director x genre interactions, TF-IDF on the title, hyperparameter search (Optuna), SHAP for explanations.
