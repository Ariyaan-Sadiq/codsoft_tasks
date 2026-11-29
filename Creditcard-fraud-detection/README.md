# Credit Card Fraud Detection

Detects fraudulent card transactions (Logistic Regression / Random Forest, with class-weighting, SMOTE and
undersampling compared) and serves the result in a Streamlit app.

## Live Demo:[Credit Card Fraud Detection App](https://codsofttasks-5yhuweaoiyehpddhgawmoh.streamlit.app/)

## Run locally
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
# 1) Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
#    and place it at data/creditcard.csv   (this folder is git-ignored; the file is ~150 MB)
python train.py --data data/creditcard.csv
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
Commit `models/` and `assets/` (small) but never `data/`. Then on share.streamlit.io choose this repo and `app.py`.
The deployed app uses only the saved model; it never needs the raw dataset.

## Why the metrics aren't "accuracy"
Fraud is ~0.17% of transactions, so accuracy is meaningless. We report precision, recall, F1 and PR-AUC.
