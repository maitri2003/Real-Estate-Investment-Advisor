# streamlit_app.py
"""
Streamlit Inference App for Real Estate Investment Advisor

- Load classifier model (RandomForest or tuned RF) and artifacts from:
    ../models/classification/  (model .joblib)
    ../artifacts/              (features_classification.joblib, classifier_scaler.joblib)
- Load cleaned dataset for default values from:
    ../data/processed/cleaned_housing_data.csv

Run:
    streamlit run streamlit_app.py
"""

import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Optional shap
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

st.set_page_config(page_title="Real Estate Investment Advisor", layout="wide")

# -------------------------
# Paths (edit if needed)
# -------------------------
CLEANED_CSV = os.path.join("..", "data", "processed", "cleaned_housing_data.csv")
ARTIFACTS_DIR = os.path.join("..", "artifacts")
CLASS_MODEL_DIR = os.path.join("..", "models", "classification")

# Candidate model filenames to try (in order)
CANDIDATE_MODELS = [
    os.path.join(CLASS_MODEL_DIR, "rf_random_search_best.joblib"),
    os.path.join(CLASS_MODEL_DIR, "RandomForest.joblib"),
    os.path.join(CLASS_MODEL_DIR, "RandomForest.joblib"),
    os.path.join(CLASS_MODEL_DIR, "RandomForestClassifier.joblib"),
]
# fallback: pick any .joblib file in CLASS_MODEL_DIR
if os.path.exists(CLASS_MODEL_DIR):
    for f in os.listdir(CLASS_MODEL_DIR):
        if f.endswith(".joblib") and os.path.join(CLASS_MODEL_DIR, f) not in CANDIDATE_MODELS:
            CANDIDATE_MODELS.append(os.path.join(CLASS_MODEL_DIR, f))


# -------------------------
# Helpers to load artifacts
# -------------------------
@st.cache_data
def load_cleaned_df():
    if os.path.exists(CLEANED_CSV):
        return pd.read_csv(CLEANED_CSV)
    return None

@st.cache_data
def load_feature_list():
    # try common keys
    for name in ["features_classification.joblib", "classifier_feature_list.joblib", "model_feature_list_all.joblib"]:
        p = os.path.join(ARTIFACTS_DIR, name)
        if os.path.exists(p):
            return joblib.load(p)
    # fallback: try any features_*.joblib
    for f in os.listdir(ARTIFACTS_DIR) if os.path.exists(ARTIFACTS_DIR) else []:
        if f.startswith("features") and f.endswith(".joblib"):
            return joblib.load(os.path.join(ARTIFACTS_DIR, f))
    return None

@st.cache_data
def load_scaler():
    p = os.path.join(ARTIFACTS_DIR, "classifier_scaler.joblib")
    if os.path.exists(p):
        return joblib.load(p)
    # fallback: check other names
    for f in os.listdir(ARTIFACTS_DIR) if os.path.exists(ARTIFACTS_DIR) else []:
        if "scaler" in f and f.endswith(".joblib"):
            return joblib.load(os.path.join(ARTIFACTS_DIR, f))
    return None

@st.cache_data
def load_model():
    for p in CANDIDATE_MODELS:
        if os.path.exists(p):
            try:
                return joblib.load(p)
            except Exception:
                continue
    # fallback: try any joblib in CLASS_MODEL_DIR
    if os.path.exists(CLASS_MODEL_DIR):
        for f in os.listdir(CLASS_MODEL_DIR):
            if f.endswith(".joblib"):
                try:
                    return joblib.load(os.path.join(CLASS_MODEL_DIR, f))
                except Exception:
                    continue
    return None

# -------------------------
# Startup: load data & artifacts
# -------------------------
st.title("🏠 Real Estate Investment Advisor — Inference")

with st.spinner("Loading model and artifacts..."):
    df = load_cleaned_df()
    feature_list = load_feature_list()
    scaler = load_scaler()
    model = load_model()

if model is None:
    st.error("No classification model found in ../models/classification/. Place a .joblib model there.")
    st.stop()

st.sidebar.header("Model info")
st.sidebar.write(type(model).__name__)
st.sidebar.write("Features loaded:", len(feature_list) if feature_list else "unknown")

# -------------------------
# Build input form
# -------------------------
st.markdown("## Input property features")
st.write("Enter property feature values below. Defaults are dataset medians where available.")

# Determine numeric features and defaults
if feature_list is None:
    # If no saved feature list, infer from cleaned df numeric columns minus targets
    if df is not None:
        candidates = df.select_dtypes(include=[np.number]).columns.tolist()
        candidates = [c for c in candidates if c not in ("Good_Investment", "Future_Price_5Y")]
        feature_list = candidates
    else:
        st.error("No feature list and no cleaned dataset to infer defaults from.")
        st.stop()

# Prepare default values
defaults = {}
if df is not None:
    for f in feature_list:
        if f in df.columns:
            defaults[f] = float(df[f].median(skipna=True))
        else:
            defaults[f] = 0.0
else:
    defaults = {f: 0.0 for f in feature_list}

# Limit number of features shown initially to keep form usable on small screens
MAX_VISIBLE = 50
visible_features = feature_list[:MAX_VISIBLE]

# Create two-column grid for inputs
cols = st.columns(2)
inputs = {}
for i, f in enumerate(visible_features):
    col = cols[i % 2]
    # use number_input with sensible range
    default_val = defaults.get(f, 0.0)
    # establish step based on magnitude
    step = 0.1 if abs(default_val) < 10 else max(1.0, abs(default_val) * 0.01)
    inputs[f] = col.number_input(label=f, value=float(default_val), step=float(step), format="%.3f")

# If there are more features, allow user to expand
if len(feature_list) > MAX_VISIBLE:
    with st.expander(f"Show remaining {len(feature_list)-MAX_VISIBLE} features"):
        cols2 = st.columns(2)
        for j, f in enumerate(feature_list[MAX_VISIBLE:]):
            col = cols2[j % 2]
            default_val = defaults.get(f, 0.0)
            step = 0.1 if abs(default_val) < 10 else max(1.0, abs(default_val) * 0.01)
            inputs[f] = col.number_input(label=f, value=float(default_val), step=float(step), format="%.3f")

# Optional: allow choosing a sample row from dataset to auto-fill inputs
if df is not None:
    st.markdown("---")
    st.write("Or select an example row from dataset to pre-fill inputs")
    idx = st.number_input("Row index (0-based)", min_value=0, max_value=max(0, df.shape[0]-1), value=0)
    if st.button("Load example row"):
        row = df.iloc[int(idx)]
        for f in feature_list:
            if f in row.index:
                try:
                    inputs[f] = float(row[f]) if pd.notna(row[f]) else inputs.get(f, 0.0)
                except Exception:
                    inputs[f] = inputs.get(f, 0.0)
        st.success(f"Loaded row {idx}")

# -------------------------
# Predict & Explain
# -------------------------
if st.button("Predict & Explain"):
    # build feature vector
    X_in = pd.DataFrame([ {f: inputs.get(f, 0.0) for f in feature_list} ])
    # scale if scaler present
    if scaler is not None:
        try:
            X_scaled = scaler.transform(X_in)
        except Exception:
            # scaler might expect different feature order/cols; fallback to direct array
            X_scaled = X_in.values
    else:
        X_scaled = X_in.values

    # run prediction
    try:
        proba = model.predict_proba(X_scaled)[:, 1][0] if hasattr(model, "predict_proba") else None
        pred = model.predict(X_scaled)[0]
    except Exception as e:
        st.error(f"Model prediction failed: {e}")
        st.stop()

    # show results
    st.markdown("### Prediction")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Good Investment?", "Yes" if int(pred) == 1 else "No")
    with col2:
        if proba is not None:
            st.progress(proba)
            st.write(f"Probability (class=1): {proba:.3f}")
        else:
            st.write("Probability not available for this model.")

    # SHAP explanation or fallback feature-contribution proxy
    st.markdown("### Explanation — top feature contributions")
    explanation_fig = None

    # Try SHAP if available and model is tree-based
    if HAS_SHAP:
        try:
            # prefer TreeExplainer for tree models; else fallback to Kernel
            if "Tree" in type(model).__name__ or "RandomForest" in type(model).__name__ or "XGB" in type(model).__name__:
                explainer = shap.TreeExplainer(model)
                # shap expects raw features (not scaled) for some explainers; try both
                try:
                    shap_vals = explainer.shap_values(X_in)
                except Exception:
                    shap_vals = explainer.shap_values(X_scaled)
            else:
                explainer = shap.KernelExplainer(model.predict_proba if hasattr(model, "predict_proba") else model.predict, shap.sample(X_scaled, nsamples=min(50, X_scaled.shape[0])))
                shap_vals = explainer.shap_values(X_scaled, nsamples=100)
            # shap_vals might be list for classifier; pick class-1 values if list
            if isinstance(shap_vals, list):
                idx = 1 if len(shap_vals) > 1 else 0
                sv = np.array(shap_vals[idx])[0]
            else:
                sv = np.array(shap_vals)[0]
            # create bar chart of top absolute contributions
            feat_names = X_in.columns.tolist()
            contrib = pd.Series(sv, index=feat_names)
            topk = min(10, len(contrib))
            top = contrib.abs().sort_values(ascending=False).head(topk)
            top_signed = contrib[top.index]  # keep sign
            fig, ax = plt.subplots(figsize=(7, max(3, 0.4*topk + 1)))
            top_signed.sort_values().plot(kind="barh", ax=ax)
            ax.set_xlabel("SHAP value (impact on model output)")
            ax.set_title("Top feature contributions (SHAP)")
            st.pyplot(fig)
            explanation_fig = fig
        except Exception as e:
            st.warning(f"SHAP explanation failed: {e}")

    # Fallback: use model.feature_importances_ (if tree) times (value - median) as proxy
    if explanation_fig is None:
        try:
            if hasattr(model, "feature_importances_"):
                fi = pd.Series(model.feature_importances_, index=feature_list)
                # use difference from median as direction
                med = pd.Series([defaults.get(f, 0.0) for f in feature_list], index=feature_list)
                diff = (X_in.iloc[0] - med)
                proxy = fi * diff.abs()
                topk = min(10, len(proxy))
                top = proxy.sort_values(ascending=False).head(topk)
                signed = (fi * diff).loc[top.index]  # sign indicates direction
                fig, ax = plt.subplots(figsize=(7, max(3, 0.4*topk + 1)))
                signed.sort_values().plot(kind="barh", ax=ax)
                ax.set_xlabel("Proxy importance × signed difference")
                ax.set_title("Top feature contributions (proxy using feature_importances_)")
                st.pyplot(fig)
            else:
                st.info("No model feature_importances_ available; cannot produce proxy explanation.")
        except Exception as e:
            st.warning(f"Explanation fallback failed: {e}")

    # Optionally allow download of the input + prediction
    out_df = X_in.copy()
    out_df["pred"] = int(pred)
    out_df["prob_class1"] = float(proba) if proba is not None else None
    csv = out_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download prediction CSV", csv, file_name="prediction.csv", mime="text/csv")

st.markdown("---")
st.write("App notes: uses model & artifacts saved under ../models/classification and ../artifacts.")
