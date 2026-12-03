"""
Heart Disease Risk Predictor - Streamlit app (Milestone 2, Part B)

Loads the trained scikit-learn pipeline (classification_model.joblib) and
predicts whether a patient is likely to have heart disease from 13 clinical
features of the UCI Heart Disease (Cleveland) dataset.

Run locally:  streamlit run classification_app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "classification_model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="🫀", layout="wide")


# ---------------------------------------------------------------- load model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


model = load_model()
metrics = load_metrics()

# Friendly labels shown to the user -> raw values the model was trained on
SEX = {"Male": "Male", "Female": "Female"}
CHEST_PAIN = {
    "Typical angina": "typical angina",
    "Atypical angina": "atypical angina",
    "Non-anginal pain": "non-anginal",
    "Asymptomatic (no chest pain)": "asymptomatic",
}
RESTECG = {
    "Normal": "normal",
    "ST-T wave abnormality": "st-t abnormality",
    "Left ventricular hypertrophy": "lv hypertrophy",
}
YES_NO = {"No": "False", "Yes": "True"}
SLOPE = {"Upsloping": "upsloping", "Flat": "flat", "Downsloping": "downsloping"}
THAL = {
    "Normal": "normal",
    "Fixed defect": "fixed defect",
    "Reversible defect": "reversable defect",  # spelling as in the dataset
}

# ---------------------------------------------------------------- header
st.title("🫀 Heart Disease Risk Predictor")
st.markdown(
    "This app uses a machine learning model trained on the **UCI Heart Disease "
    "(Cleveland) dataset** to estimate whether a patient is likely to have heart disease."
)

with st.expander("ℹ️ How to use this app", expanded=True):
    st.markdown(
        """
1. Enter the patient's details in the three sections below (hover over **?** for help).
2. Click **Predict** at the bottom of the form.
3. The result shows the predicted class and the model's estimated probability of heart disease.

Default values are typical values from the dataset, so you can also click **Predict** straight away to try it.
"""
    )

# ---------------------------------------------------------------- inputs
with st.form("patient_form"):
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.subheader("👤 Patient profile")
        age = st.number_input("Age (years)", min_value=20, max_value=90, value=55, step=1)
        sex = st.radio("Sex", list(SEX), horizontal=True)
        trestbps = st.number_input(
            "Resting blood pressure (mm Hg)", min_value=80, max_value=220, value=130, step=1,
            help="Blood pressure measured at rest on admission to hospital.",
        )
        chol = st.number_input(
            "Serum cholesterol (mg/dl)", min_value=100, max_value=600, value=240, step=1
        )
        fbs = st.radio(
            "Fasting blood sugar > 120 mg/dl?", list(YES_NO), horizontal=True,
        )

    with col2:
        st.subheader("💓 Symptoms & ECG")
        cp = st.selectbox(
            "Chest pain type", list(CHEST_PAIN), index=3,
            help="Type of chest pain the patient reports.",
        )
        restecg = st.selectbox("Resting ECG result", list(RESTECG))
        exang = st.radio(
            "Chest pain (angina) during exercise?", list(YES_NO), horizontal=True,
        )
        thalch = st.slider(
            "Maximum heart rate achieved (bpm)", min_value=60, max_value=210, value=150,
            help="Highest heart rate reached during the exercise stress test.",
        )

    with col3:
        st.subheader("🩺 Stress test & imaging")
        oldpeak = st.slider(
            "ST depression (oldpeak)", min_value=0.0, max_value=6.5, value=1.0, step=0.1,
            help="ST depression on the ECG induced by exercise relative to rest.",
        )
        slope = st.selectbox(
            "Slope of peak exercise ST segment", list(SLOPE), index=1,
        )
        ca = st.selectbox(
            "Major vessels coloured by fluoroscopy", [0, 1, 2, 3],
            help="Number of major blood vessels (0-3) visible on fluoroscopy.",
        )
        thal = st.selectbox(
            "Thalassemia test result", list(THAL),
            help="Result of the thallium stress test.",
        )

    submitted = st.form_submit_button("🔍 Predict", type="primary", width="stretch")

# ---------------------------------------------------------------- prediction
if submitted:
    patient = pd.DataFrame([{
        "age": age,
        "trestbps": trestbps,
        "chol": chol,
        "thalch": thalch,
        "oldpeak": oldpeak,
        "ca": float(ca),
        "sex": SEX[sex],
        "cp": CHEST_PAIN[cp],
        "fbs": YES_NO[fbs],
        "restecg": RESTECG[restecg],
        "exang": YES_NO[exang],
        "slope": SLOPE[slope],
        "thal": THAL[thal],
    }])

    prediction = int(model.predict(patient)[0])
    probability = float(model.predict_proba(patient)[0, 1])

    st.divider()
    st.subheader("Prediction result")
    res_col, prob_col = st.columns([2, 1], gap="large")
    with res_col:
        if prediction == 1:
            st.error(
                "**Heart disease likely.** The model classifies this patient as "
                "**having heart disease**.", icon="⚠️",
            )
        else:
            st.success(
                "**Heart disease unlikely.** The model classifies this patient as "
                "**not having heart disease**.", icon="✅",
            )
        st.progress(probability, text=f"Estimated probability of heart disease: {probability:.0%}")
    with prob_col:
        st.metric("Probability of heart disease", f"{probability:.1%}")

    with st.expander("See the values sent to the model"):
        st.dataframe(patient.T.astype(str).rename(columns={0: "value"}), width="stretch")

# ---------------------------------------------------------------- about
st.divider()
with st.expander("📊 About the model"):
    if metrics:
        st.markdown(
            f"**Model:** {metrics['model']} inside a scikit-learn pipeline "
            "(median / most-frequent imputation, scaling, one-hot encoding). "
            f"Trained on {metrics['n_train']} patients and tested on "
            f"{metrics['n_test']} held-out patients."
        )
        m = st.columns(5)
        m[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
        m[1].metric("Precision", f"{metrics['precision']:.1%}")
        m[2].metric("Recall", f"{metrics['recall']:.1%}")
        m[3].metric("F1-score", f"{metrics['f1']:.1%}")
        m[4].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    else:
        st.markdown("Model: scikit-learn classification pipeline trained on the Cleveland cohort.")
    st.markdown(
        "**Target:** the original diagnosis `num` (0-4) was converted to "
        "0 = no heart disease, 1 = heart disease (num > 0)."
    )

st.caption(
    "⚠️ For educational purposes only. This app is not a medical device and must not "
    "be used to diagnose or treat any condition. Consult a qualified healthcare professional."
)
