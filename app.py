"""
app.py
Explainable COPD Screening & Severity Classification Clinical Decision-Support Prototype
Run: streamlit run app.py
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
MOD_DIR = os.path.join(BASE_DIR, "models")
RES_DIR = os.path.join(BASE_DIR, "results")

st.set_page_config(page_title="COPD Explainable CDS Prototype", layout="wide")


@st.cache_resource
def load_artifacts():
    t1_models = joblib.load(os.path.join(MOD_DIR, "t1_models.joblib"))
    iso = joblib.load(os.path.join(MOD_DIR, "t1_best_isotonic.joblib"))
    with open(os.path.join(RES_DIR, "T1.json"), "r") as f:
        t1_meta = json.load(f)
    return t1_models, iso, t1_meta


def main():
    st.title("Explainable COPD Screening & Severity Clinical Decision-Support Prototype")
    st.warning(
        "**RESEARCH PROTOTYPE ONLY — NOT FOR AUTONOMOUS DIAGNOSIS.** "
        "Outputs support clinical judgement and do not replace physician assessment or confirmatory spirometry."
    )

    t1_models, iso, t1_meta = load_artifacts()
    best_name = t1_meta["best_model_name"]
    tree_name = "XGBoost" if "XGBoost" in t1_models else "Random Forest"
    pipe_risk = t1_models[best_name]
    pipe_tree = t1_models[tree_name]
    spec90_th = t1_meta["best"]["at_90pct_sensitivity"]["threshold"]

    col_in, col_out = st.columns([1.05, 1.45], gap="large")

    with col_in:
        st.subheader("Patient Clinical Inputs")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age (years, 40–79)", min_value=18, max_value=100, value=62)
        sex = c2.selectbox("Sex", ["Male", "Female"], index=0)
        bmi = c1.number_input("BMI (kg/m², 12–70)", min_value=5.0, max_value=95.0, value=24.8, step=0.1)
        smk_str = c2.selectbox("Smoking status", ["Never", "Former", "Current"], index=2)
        pack_years = st.slider("Smoking exposure (pack-years)", min_value=0.0, max_value=150.0, value=34.0, step=1.0)

        st.markdown("**Respiratory Symptoms**")
        s1, s2 = st.columns(2)
        wheeze = s1.checkbox("Wheezing (past 12 months)", value=True)
        cough = s2.checkbox("Chronic cough", value=True)
        phlegm = s1.checkbox("Chronic phlegm", value=False)
        dyspnoea = s2.checkbox("Exertional dyspnoea", value=True)

        st.markdown("**Optional Pulmonary Function Inputs (for GOLD Staging)**")
        has_pft = st.checkbox("Include spirometry values", value=True)
        fev1_fvc = st.number_input("FEV1/FVC ratio", min_value=0.15, max_value=1.00, value=0.61, step=0.01, disabled=not has_pft)
        fev1_pp = st.number_input("FEV1 % predicted", min_value=10.0, max_value=160.0, value=64.0, step=1.0, disabled=not has_pft)

        # Physiological range validation
        errs = []
        if not (40 <= age <= 79):
            errs.append("Age must fall within the target adult range (40–79 years).")
        if not (12.0 <= bmi <= 70.0):
            errs.append("BMI outside physiological bounds (12–70 kg/m²).")
        if smk_str == "Never" and pack_years > 0:
            errs.append("Pack-years must be 0 for never-smokers.")
        if errs:
            for e in errs:
                st.error(e)
            st.stop()

    smk_code = {"Never": 0.0, "Former": 1.0, "Current": 2.0}[smk_str]
    row = pd.DataFrame([{
        "age": float(age),
        "female": 1.0 if sex == "Female" else 0.0,
        "bmi": float(bmi),
        "smoking_status": smk_code,
        "current_smoker": 1.0 if smk_str == "Current" else 0.0,
        "ever_smoker": 1.0 if smk_str != "Never" else 0.0,
        "pack_years": float(pack_years),
        "cough": 1.0 if cough else 0.0,
        "phlegm": 1.0 if phlegm else 0.0,
        "wheeze": 1.0 if wheeze else 0.0,
        "dyspnoea": 1.0 if dyspnoea else 0.0,
    }])

    raw_p = float(pipe_risk.predict_proba(row)[:, 1][0])
    if best_name == t1_meta["best_model_name"]:
        cal_p = float(iso.predict([raw_p])[0])
    else:
        cal_p = raw_p

    with col_out:
        st.subheader("Screening Assessment & Local Explanation")
        m1, m2, m3 = st.columns(3)
        m1.metric("Calibrated Obstruction Risk", f"{cal_p*100:.1f}%", delta=f"Model: {best_name}")
        referred = raw_p >= spec90_th
        m2.metric("Spirometry Triage (90% Sens.)", "REFER" if referred else "Routine Care")
        if has_pft:
            if fev1_fvc < 0.70:
                if fev1_pp >= 80:
                    g, g_sub = "GOLD 1", "Mild (FEV1 ≥ 80%)"
                elif fev1_pp >= 50:
                    g, g_sub = "GOLD 2", "Moderate (50–79%)"
                elif fev1_pp >= 30:
                    g, g_sub = "GOLD 3", "Severe (30–49%)"
                else:
                    g, g_sub = "GOLD 4", "Very severe (<30%)"
            else:
                g, g_sub = "None", "FEV1/FVC ≥ 0.70"
            m3.metric("Spirometric GOLD Grade", g, delta=g_sub, delta_color="off")
        else:
            m3.metric("Spirometric GOLD Grade", "Not entered")

        # Risk gauge bar
        st.progress(min(max(cal_p, 0.0), 1.0), text=f"Predicted calibrated airflow obstruction probability: {cal_p*100:.1f}%")

        # Per-patient SHAP waterfall
        prep = pipe_tree.named_steps["prep"]
        clf_tree = pipe_tree.named_steps["clf"]
        X_arr = prep.transform(row)
        fnames = list(prep.get_feature_names_out())
        expl = shap.TreeExplainer(clf_tree)
        sv = expl(X_arr)
        vals = sv.values[0, :, 1] if sv.values.ndim == 3 else sv.values[0]
        base_v = sv.base_values[0, 1] if np.ndim(sv.base_values) == 2 else (sv.base_values[0] if np.ndim(sv.base_values) == 1 else float(sv.base_values))

        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        exp_obj = shap.Explanation(values=vals, base_values=float(base_v), data=X_arr[0], feature_names=fnames)
        shap.plots.waterfall(exp_obj, max_display=8, show=False)
        plt.title("Patient-Level SHAP Risk Contributions", fontsize=10, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
