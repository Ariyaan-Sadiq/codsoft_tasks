# Sales Prediction (Streamlit)

🚀 **Live Demo:** [View the App on Streamlit](https://codsofttasks-4rxdeuouqewwbpv4twqrss.streamlit.app/)

## Run locally
```
pip install -r requirements.txt
python train.py        # trains models, writes model.joblib + metrics.json
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo (include `data/advertising.csv`, `model.joblib`, `metrics.json`).
2. On share.streamlit.io choose the repo, main file `app.py`.
3. Keep the scikit-learn version in `requirements.txt` the same as the one used to train
   (pin it, e.g. `scikit-learn==1.9.1`) so `model.joblib` loads cleanly, or run `train.py` on deploy.
