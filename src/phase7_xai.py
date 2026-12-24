"""
phase7_xai.py
Phase 7: Explainability (SHAP TreeExplainer + LIME + Bootstrap Stability)
- Computes SHAP values for best tree model (XGBoost or Random Forest among T1 models)
- Evaluates LIME on 200 random test cases (top-3 and top-5 overlap % with per-case SHAP)
- Computes Spearman rank correlation of global SHAP importances across 100 bootstrap resamples
- Determines direction of top-3 features (Spearman/Pearson correlation between feature & SHAP value)
- Saves beeswarm & bar/dependence 600 DPI plots and results/xai.json
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(__file__))

BASE_DIR = r"C:\Users\laska\Downloads\Ajay Research\copd"
DATA_PATH = os.path.join(BASE_DIR, "data", "analytic.parquet")
RES_DIR = os.path.join(BASE_DIR, "results")
MOD_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

T1_FEATURES = ["age", "female", "bmi", "smoking_status", "current_smoker", "ever_smoker", "pack_years", "cough", "phlegm", "wheeze", "dyspnoea"]

NICE_NAMES = {
    "age": "Age (years)",
    "female": "Female sex",
    "bmi": "BMI (kg/m²)",
    "smoking_status": "Smoking status",
    "current_smoker": "Current smoker",
    "ever_smoker": "Ever smoked (≥100 cigs)",
    "pack_years": "Smoking pack-years",
    "cough": "Chronic cough",
    "phlegm": "Chronic phlegm",
    "wheeze": "Wheezing (past 12 mo)",
    "dyspnoea": "Exertional dyspnoea",
    "bmi_cat": "BMI category",
    "symptom_score": "Symptom score",
    "age_x_packyears": "Age × pack-years",
    "age_x_smoker": "Age × current smoker",
    "bmi_missing": "BMI missing flag",
    "smoking_status_missing": "Smoking missing flag",
    "pack_years_missing": "Pack-years missing flag",
    "cough_missing": "Cough missing flag",
    "phlegm_missing": "Phlegm missing flag",
    "wheeze_missing": "Wheeze missing flag",
    "dyspnoea_missing": "Dyspnoea missing flag",
}


def main():
    df = pd.read_parquet(DATA_PATH)
    tr_df = df[df["split_internal"] == "train"].reset_index(drop=True)
    te_df = df[df["split_internal"] == "test"].reset_index(drop=True)

    with open(os.path.join(RES_DIR, "T1.json"), "r") as f:
        t1_info = json.load(f)
    trained_models = joblib.load(os.path.join(MOD_DIR, "t1_models.joblib"))

    # Select best tree model (or best overall if tree)
    tree_candidates = [m for m in ["XGBoost", "Random Forest"] if m in trained_models]
    best_tree_name = max(tree_candidates, key=lambda m: t1_info["models"][m]["auroc"]["point"])
    pipe = trained_models[best_tree_name]
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    X_tr_arr = prep.transform(tr_df[T1_FEATURES])
    X_te_arr = prep.transform(te_df[T1_FEATURES])
    feat_names = list(prep.get_feature_names_out())
    nice_feat_names = [NICE_NAMES.get(c, c) for c in feat_names]

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_te_arr)
    # Handle RF (list or 3D ndarray [n, f, 2]) vs XGBoost (2D [n, f])
    if isinstance(sv, list):
        shap_vals = np.asarray(sv[1])
    elif sv.ndim == 3:
        shap_vals = sv[:, :, 1]
    else:
        shap_vals = np.asarray(sv)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(mean_abs)[::-1]

    top_features = []
    for idx in order[:10]:
        fname = feat_names[idx]
        corr, _ = spearmanr(X_te_arr[:, idx], shap_vals[:, idx])
        corr = 0.0 if np.isnan(corr) else float(corr)
        direction = "higher values increase predicted obstruction risk" if corr > 0.05 else ("higher values decrease predicted obstruction risk" if corr < -0.05 else "non-monotonic effect")
        top_features.append({
            "feature": fname,
            "display_name": nice_feat_names[idx],
            "mean_abs_shap": round(float(mean_abs[idx]), 4),
            "spearman_val_vs_shap": round(corr, 3),
            "direction": direction,
        })

    # Bootstrap rank correlation (100 resamples of test SHAP matrix)
    rng = np.random.default_rng(42)
    base_ranks = np.argsort(np.argsort(-mean_abs))
    n_te = len(X_te_arr)
    rhos = []
    for _ in range(100):
        idx = rng.integers(0, n_te, size=n_te)
        m_b = np.mean(np.abs(shap_vals[idx]), axis=0)
        rho, _ = spearmanr(mean_abs, m_b)
        rhos.append(float(rho))
    boot_rho_mean = float(np.mean(rhos))
    boot_rho_sd = float(np.std(rhos, ddof=1))

    # LIME vs SHAP agreement on 200 random test cases (in raw/transformed feature space matching explainer)
    lime_exp = LimeTabularExplainer(
        training_data=X_tr_arr.astype(float),
        feature_names=feat_names,
        class_names=["No Obstruction", "Obstruction"],
        mode="classification",
        discretize_continuous=False,
        feature_selection="highest_weights",
        random_state=42,
    )
    sample_idx = rng.choice(n_te, size=min(200, n_te), replace=False)
    agree_k3, agree_k5 = [], []
    for i_row in sample_idx:
        exp = lime_exp.explain_instance(
            X_te_arr[i_row].astype(float),
            clf.predict_proba,
            num_features=5,
            num_samples=500,
        )
        # Extract feature indices via local_exp[1] -> list of (feat_idx, weight)
        lime_sorted = sorted(exp.local_exp[1], key=lambda x: abs(x[1]), reverse=True)
        lime_top3 = set(x[0] for x in lime_sorted[:3])
        lime_top5 = set(x[0] for x in lime_sorted[:5])

        shap_sorted = np.argsort(np.abs(shap_vals[i_row]))[::-1]
        shap_top3 = set(int(x) for x in shap_sorted[:3])
        shap_top5 = set(int(x) for x in shap_sorted[:5])

        agree_k3.append(len(lime_top3 & shap_top3) / 3.0)
        agree_k5.append(len(lime_top5 & shap_top5) / 5.0)

    # Save 600 DPI Fig. 5 SHAP Beeswarm + Top-10 Bar summary
    plt.figure(figsize=(8.0, 5.2))
    shap.summary_plot(shap_vals, pd.DataFrame(X_te_arr, columns=nice_feat_names), max_display=10, show=False)
    plt.title(f"Global SHAP Feature Impact ({best_tree_name}, Test Set)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig5_path = os.path.join(FIG_DIR, "fig5_shap_beeswarm_600dpi.png")
    plt.savefig(fig5_path, dpi=600, bbox_inches="tight")
    plt.close()

    xai_json = {
        "tree_model_explained": best_tree_name,
        "best_overall_t1_model": t1_info["best_model_name"],
        "n_test_explained": int(n_te),
        "n_lime_sampled": int(len(sample_idx)),
        "top_features": top_features,
        "lime_shap_top3_agreement_pct": round(float(np.mean(agree_k3) * 100.0), 1),
        "lime_shap_top5_agreement_pct": round(float(np.mean(agree_k5) * 100.0), 1),
        "bootstrap_rank_corr_mean": round(boot_rho_mean, 2),
        "bootstrap_rank_corr_sd": round(boot_rho_sd, 3),
    }
    with open(os.path.join(RES_DIR, "xai.json"), "w", encoding="utf-8") as f:
        json.dump(xai_json, f, indent=2)
    print(f"[+] Saved results/xai.json & {fig5_path} | Top3={[f['display_name'] for f in top_features[:3]]} | LIME-SHAP top3={xai_json['lime_shap_top3_agreement_pct']}% | Boot rho={xai_json['bootstrap_rank_corr_mean']}")


if __name__ == "__main__":
    main()
