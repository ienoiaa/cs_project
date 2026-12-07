"""VinoTier – White Wine Quality Tier Predictor (Streamlit app).

Run locally:  streamlit run app.py
"""
import io
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from wine_utils import FEATURE_INFO, RAW_FEATURES, CLASS_NAMES, validate_row, batch_predict

BASE = Path(__file__).parent
TIER_COLORS = {"Low": "#c0504d", "Medium": "#e8a33d", "High": "#4f81bd"}
TIER_TEXT = {
    "Low": "likely to score **5 or below** with a tasting panel. Consider reviewing the batch before release.",
    "Medium": "likely to score **6** – an average, acceptable white wine.",
    "High": "likely to score **7 or above** – a good candidate for premium release or competition.",
}
LOW_CONFIDENCE = 0.50

st.set_page_config(page_title="VinoTier – Wine Quality Tier", page_icon="🍷", layout="wide")


# ---------- loading ----------
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    pipe = joblib.load(BASE / "model" / "wine_tier_pipeline.joblib")
    meta = json.loads((BASE / "model" / "model_metadata.json").read_text())
    return pipe, meta


try:
    pipe, meta = load_model()
except Exception:
    st.error("The prediction model could not be loaded. Please make sure the `model/` folder "
             "is present and contact the developers.")
    st.stop()

MEDIANS = meta["train_medians"]


# ---------- helpers ----------
def explain(row_df, k):
    """What-if explanation: change in P(predicted tier) when a feature is set to its typical value."""
    base = pipe.predict_proba(row_df)[0][k]
    alts = pd.concat([row_df] * len(RAW_FEATURES), ignore_index=True)
    for i, f in enumerate(RAW_FEATURES):
        alts.loc[i, f] = MEDIANS[f]
    probs = pipe.predict_proba(alts)[:, k]
    return pd.Series(base - probs, index=RAW_FEATURES).sort_values(key=np.abs, ascending=False)


def describe_feature(f, value, effect):
    label, unit = FEATURE_INFO[f][0], FEATURE_INFO[f][1]
    typical = MEDIANS[f]
    direction = "higher" if value > typical else "lower" if value < typical else "equal to"
    helps = "supports" if effect > 0 else "works against"
    return (f"**{label}** = {value:g} {unit} ({direction} than the typical {typical:g}) "
            f"→ {helps} this result ({effect:+.1%})")


def predict_one(values):
    row = pd.DataFrame([values])[RAW_FEATURES].astype(float)
    proba = pipe.predict_proba(row)[0]
    k = int(np.argmax(proba))
    return row, proba, k


# ---------- sidebar ----------
st.sidebar.title("🍷 VinoTier")
page = st.sidebar.radio("Go to", ["Predict", "Batch prediction (CSV)", "History", "About the Model"])
st.sidebar.markdown("---")
st.sidebar.caption("Predicts the quality tier of a **white** wine from routine lab tests. "
                   "For screening and educational use only – it does not replace a tasting panel.")

if "history" not in st.session_state:
    st.session_state.history = []


# ---------- Predict ----------
if page == "Predict":
    st.title("White Wine Quality Tier Predictor")
    st.write("Enter the lab results of one white wine sample. All fields are required. "
             "Values start at a typical white wine; change them to match your sample.")

    with st.form("predict_form"):
        cols = st.columns(3)
        values = {}
        for i, (f, (label, unit, lo, hi, default, step)) in enumerate(FEATURE_INFO.items()):
            with cols[i % 3]:
                values[f] = st.number_input(
                    f"{label}" + (f" ({unit})" if unit else ""), min_value=float(lo), max_value=float(hi),
                    value=float(default), step=float(step), format="%.4f" if step < 0.001 else "%.3f",
                    help=f"Accepted range: {lo} – {hi} {unit}")
        submitted = st.form_submit_button("Predict quality tier", type="primary", width="stretch")

    if submitted:
        problems = validate_row(values)
        if problems:
            st.error("Please fix the following before predicting:\n\n" + "\n".join(f"- {p}" for p in problems))
        else:
            try:
                row, proba, k = predict_one(values)
                tier, conf = CLASS_NAMES[k], proba[k]
                st.markdown("---")
                c1, c2 = st.columns([1, 1])
                with c1:
                    st.markdown(f"<h2 style='color:{TIER_COLORS[tier]};margin-bottom:0'>{tier} quality</h2>",
                                unsafe_allow_html=True)
                    st.markdown(f"This wine is {TIER_TEXT[tier]}")
                    st.metric("Model confidence", f"{conf:.0%}")
                    if conf < LOW_CONFIDENCE:
                        st.warning("Low confidence: this wine is close to a tier boundary. "
                                   "We recommend confirming with a tasting panel.")
                with c2:
                    st.markdown("**Probability for each tier**")
                    for name, p in zip(CLASS_NAMES, proba):
                        st.progress(float(p), text=f"{name}: {p:.1%}")

                st.subheader("Why this prediction?")
                st.caption("Each line shows how much the chance of the predicted tier would drop if that "
                           "measurement were changed to a typical white-wine value.")
                contrib = explain(row, k)
                for f, eff in contrib.head(5).items():
                    st.markdown("- " + describe_feature(f, row.iloc[0][f], eff))
                with st.expander("See all features"):
                    chart = contrib.rename(lambda f: FEATURE_INFO[f][0]).sort_values()
                    st.bar_chart(chart, horizontal=True, height=380)

                st.session_state.history.append(
                    {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **values,
                     "predicted_tier": tier, "confidence": round(float(conf), 3)})
            except Exception:
                st.error("Something went wrong while making the prediction. Please check your inputs and try again.")


# ---------- Batch ----------
elif page == "Batch prediction (CSV)":
    st.title("Batch prediction")
    st.write("Upload a CSV with one wine per row and these 11 columns (names are not case-sensitive; "
             "spaces or underscores are both fine):")
    st.code(", ".join(RAW_FEATURES))
    template = pd.DataFrame([{f: v[4] for f, v in FEATURE_INFO.items()}])
    st.download_button("Download template CSV", template.to_csv(index=False), "wine_template.csv", "text/csv")

    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        try:
            raw = up.getvalue().decode("utf-8", errors="ignore")
            sep = ";" if raw.splitlines()[0].count(";") > raw.splitlines()[0].count(",") else ","
            data = pd.read_csv(io.StringIO(raw), sep=sep)
            if len(data) > 5000:
                st.error("Please upload at most 5,000 rows at a time.")
                st.stop()
            try:
                out, ok = batch_predict(pipe, data)
            except ValueError as e:
                st.error(str(e))
                st.stop()
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", len(out)); c2.metric("Predicted", int(ok.sum())); c3.metric("Rejected (invalid)", int((~ok).sum()))
            if ok.any():
                st.bar_chart(out.loc[ok, "predicted_tier"].value_counts().reindex(CLASS_NAMES, fill_value=0))
            st.dataframe(out, width="stretch")
            st.download_button("Download results", out.to_csv(index=False), "wine_predictions.csv", "text/csv")
        except Exception:
            st.error("This file could not be read. Please upload a valid CSV that follows the template.")


# ---------- History ----------
elif page == "History":
    st.title("Prediction history (this session)")
    if not st.session_state.history:
        st.info("No predictions yet. Make one on the Predict page.")
    else:
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, width="stretch")
        st.download_button("Download history", hist.to_csv(index=False), "prediction_history.csv", "text/csv")
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    st.caption("History is kept only while this browser tab is open. No data is stored on a server.")


# ---------- About ----------
else:
    m = meta["test_metrics"]
    st.title("About the Model")
    st.markdown(f"""
**Purpose.** Screens white wines into **Low / Medium / High** quality tiers from 11 routine lab tests,
so quality-assurance staff can prioritize which batches go to a tasting panel.

**Algorithm.** {meta['model_name']} classifier (an ensemble of randomized decision trees), chosen because it had the
best 5-fold cross-validated macro F1 ({meta['cv_macro_f1']:.3f}) among 9 algorithms compared, including Logistic
Regression and Decision Tree baselines, kNN, SVM, Random Forest, Gradient Boosting, XGBoost and a Stacking hybrid.
Tuned with randomized search. Settings: `{meta['best_params']}`.

**Pipeline.** Median imputation → feature engineering (bound SO₂, free/total SO₂ ratio, sugar/alcohol ratio) →
outlier capping (0.5–99.5 percentile) → standardization → model. Class imbalance handled with balanced class weights.

**Target.** {meta['tier_rule']}.

**Dataset.** Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T — white *Vinho Verde* wines from Portugal,
4,898 samples (3,961 after removing duplicates); {meta['n_train']} used for training, {meta['n_test']} held out for testing.
""")
    st.subheader("Test-set performance (never used for training or tuning)")
    c = st.columns(5)
    c[0].metric("Accuracy", f"{m['accuracy']:.1%}")
    c[1].metric("Macro precision", f"{m['precision_macro']:.3f}")
    c[2].metric("Macro recall", f"{m['recall_macro']:.3f}")
    c[3].metric("Macro F1", f"{m['f1_macro']:.3f}")
    c[4].metric("Macro ROC-AUC", f"{m['roc_auc_macro']:.3f}")

    l, r = st.columns(2)
    with l:
        st.markdown("**Per-class results**")
        st.dataframe(pd.DataFrame(meta["per_class"]).T.round(3), width="stretch")
        st.markdown("**Confusion matrix** (rows = actual, columns = predicted)")
        st.dataframe(pd.DataFrame(meta["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES),
                     width="stretch")
    with r:
        st.markdown("**Most important features** (permutation importance, test set)")
        imp = pd.Series(meta["feature_importance"]).rename(lambda f: FEATURE_INFO[f][0]).sort_values()
        st.bar_chart(imp, horizontal=True, height=380)

    st.markdown("**Model comparison on the test set**")
    st.dataframe(pd.DataFrame(meta["comparison_test"]).set_index("Model").round(3), width="stretch")

    st.subheader("Limitations and responsible use")
    st.markdown("""
- Trained only on Portuguese *Vinho Verde* **white** wines; results for red wines or other regions are not reliable.
- Quality labels are subjective taster scores (median of at least 3 tasters), so borderline wines are often misclassified – most errors are between neighbouring tiers.
- About 6 in 10 predictions are correct. Use it for **screening**, not as the final decision on a wine.
- No personal data is collected. Uploaded files are processed in memory and are not stored.
""")
    st.caption("CS 105 Machine Learning – Final Project. For educational purposes.")
