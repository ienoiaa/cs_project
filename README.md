# VinoTier – White Wine Quality Tier Predictor

CS 105 Machine Learning – Final Project

A machine-learning web app that predicts whether a **white wine** is **Low**, **Medium** or **High** quality
from 11 routine lab measurements (acidity, sugar, sulfur dioxide, alcohol, etc.). It is meant to help
winery quality-assurance staff decide which batches to send to a tasting panel first.

- **Dataset:** Wine Quality (UCI) – white wine subset, 4,898 samples (Cortez et al., 2009)
- **Task:** Multiclass classification – Low (quality ≤ 5), Medium (6), High (≥ 7)
- **Final model:** Tuned Extra Trees inside a full scikit-learn pipeline
- **Test results (793 held-out wines):** Accuracy 0.610 · Macro F1 0.608 · Macro ROC-AUC 0.771
  (baseline Logistic Regression: Accuracy 0.533 · Macro F1 0.532)
- **Live app:** `<paste your Streamlit Community Cloud link here>`

## Project structure

```
├── app.py                          Streamlit web app
├── wine_utils.py                   Shared preprocessing code (used by notebook AND app)
├── Wine_Quality_ML_Notebook.ipynb  EDA, preprocessing, 9 models, tuning, test evaluation
├── requirements.txt
├── data/
│   ├── winequality-white.csv       Original UCI file (semicolon-separated)
│   └── sample_batch.csv            25 test rows for trying the batch upload
├── model/
│   ├── wine_tier_pipeline.joblib   Saved pipeline (imputer → features → clipper → scaler → model)
│   └── model_metadata.json         Metrics and settings shown on the About page
├── reports/figures/                All charts from the notebook
└── .streamlit/config.toml          App theme
```

## Run locally

Requires Python 3.11+ (built and tested on 3.13).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

To re-run the full experiment, open `Wine_Quality_ML_Notebook.ipynb` in Jupyter or Google Colab
(upload `wine_utils.py` and the `data/` folder too) and run all cells (about 8 minutes on a laptop).
It overwrites `model/` with a freshly trained pipeline. Random seed 42 makes results reproducible.

## Deploy (Streamlit Community Cloud – free)

1. Push this folder to a public GitHub repository.
2. Go to https://share.streamlit.io → **Create app** → choose the repo, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.13.
4. Click **Deploy**, then paste the public link at the top of this README and in the report.

## App features

| Requirement | Where |
|---|---|
| Input form with validation (ranges, required, number type, free SO₂ ≤ total SO₂) | Predict page |
| Plain-language result with probability for each tier + low-confidence warning | Predict page |
| Explanation – top 5 features that pushed the prediction | Predict page → "Why this prediction?" |
| About the Model – algorithm, dataset source, test performance, limitations | About the Model page |
| Graceful error handling – friendly messages, no stack traces | All pages |
| **Bonus:** batch prediction via CSV upload with per-row validation and download | Batch prediction page |
| **Bonus:** prediction history with CSV export | History page |
| **Bonus:** dashboard charts (feature importance, tier counts) | About / Batch pages |

## Method summary

1. Removed 937 duplicate rows **before** splitting to prevent leakage → 3,961 wines.
2. Stratified 80/20 train/test split; test set used only once at the end.
3. Pipeline: median imputation → 3 engineered features (bound SO₂, free/total SO₂ ratio, sugar/alcohol ratio)
   → winsorizing at 0.5/99.5 percentiles → standard scaling → model. Class imbalance handled with balanced class weights.
4. Compared 9 algorithms with 5-fold stratified CV: Logistic Regression and Decision Tree (baselines), kNN, SVM,
   Random Forest, Extra Trees, Histogram Gradient Boosting, XGBoost, and a Stacking hybrid.
5. Tuned the top 3 with RandomizedSearchCV (25 candidates × 5 folds, macro F1). Extra Trees had the best CV score
   and was selected.
6. Evaluated on the test set: accuracy, precision, recall, F1 (macro and per class), confusion matrix, macro ROC-AUC,
   error analysis, permutation feature importance.

## Dataset citation

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T (licensed CC BY 4.0)

## Team

| Member | Role |
|---|---|
| _(name)_ | _(role)_ |
