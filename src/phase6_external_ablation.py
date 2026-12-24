"""
phase6_external_ablation.py
Phase 6:
1. Cross-cycle external validation: Train best T1 model on 2007-2010 (cycles E+F) using zero internal test data,
   calibrate via training OOF isotonic regression, evaluate once on 2011-2012 (cycle G).
   Compute AUROC (with 95% CI), delta vs internal, calibration slope, and Brier score -> results/external.json
2. Feature-group ablation on internal 80/20 split:
   - Remove smoking
   - Remove symptoms
   - Remove demographics/BMI
   - Include prior bronchitis/emphysema diagnosis
   Report delta AUROC with 1000-sample paired bootstrap 95% CIs.
3. Post-bronchodilator-only label sensitivity analysis -> results/ablation.json
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.special import logit

import sys
sys.path.insert(0, os.path.dirname(__file__))
from pipeline_utils import ClinicalFeatureEngineer, bootstrap_binary_ci

BASE_DIR = r"C:\Users\laska\Downloads\Ajay Research\copd"
DATA_PATH = os.path.join(BASE_DIR, "data", "analytic.parquet")
RES_DIR = os.path.join(BASE_DIR, "results")
MOD_DIR = os.path.join(BASE_DIR, "models")

T1_FEATURES = ["age", "female", "bmi", "smoking_status", "current_smoker", "ever_smoker", "pack_years", "cough", "phlegm", "wheeze", "dyspnoea"]


def make_best_estimator_copy(best_name, trained_models):
    return clone(trained_models[best_name])


def paired_auroc_delta(y_true, p_ref, p_alt, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        deltas.append(roc_auc_score(yt, p_alt[idx]) - roc_auc_score(yt, p_ref[idx]))
    pt = float(roc_auc_score(y_true, p_alt) - roc_auc_score(y_true, p_ref))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta": pt, "ci_lo": float(lo), "ci_hi": float(hi)}


def calibration_slope(y_true, y_prob):
    p = np.clip(y_prob, 1e-4, 1.0 - 1e-4)
    lp = logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, fit_intercept=True, max_iter=500)
    lr.fit(lp, y_true)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def main():
    df = pd.read_parquet(DATA_PATH)
    with open(os.path.join(RES_DIR, "T1.json"), "r") as f:
        t1_info = json.load(f)
    trained_models = joblib.load(os.path.join(MOD_DIR, "t1_models.joblib"))
    best_name = t1_info["best_model_name"]
    internal_auroc = t1_info["best"]["auroc_test"]

    # 1. Cross-cycle external validation (train on E+F, test on G)
    ef_df = df[df["split_crosscycle"] == "train_2007_2010"].reset_index(drop=True)
    g_df = df[df["split_crosscycle"] == "test_2011_2012"].reset_index(drop=True)

    ext_model = make_best_estimator_copy(best_name, trained_models)
    ext_model.fit(ef_df[T1_FEATURES], ef_df["obstruction"].values)
    # Isotonic calibration on 2007-2010 OOF
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_ef = cross_val_predict(ext_model, ef_df[T1_FEATURES], ef_df["obstruction"].values, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    iso_ef = IsotonicRegression(out_of_bounds="clip").fit(oof_ef, ef_df["obstruction"].values)

    p_g_raw = ext_model.predict_proba(g_df[T1_FEATURES])[:, 1]
    p_g_cal = iso_ef.predict(p_g_raw)
    y_g = g_df["obstruction"].values

    ci_g, _ = bootstrap_binary_ci(y_g, p_g_raw, n_boot=1000, seed=42)
    slope_raw, int_raw = calibration_slope(y_g, p_g_raw)
    slope_cal, int_cal = calibration_slope(y_g, p_g_cal)
    ext_auroc_pct = round(ci_g["auroc"]["point"] * 100.0, 1)
    delta_ext = round(ext_auroc_pct - internal_auroc, 1)

    external = {
        "best_model": best_name,
        "n_train_2007_2010": int(len(ef_df)),
        "n_test_2011_2012": int(len(g_df)),
        "obstr_test_n": int(y_g.sum()),
        "obstr_test_pct": round(float(y_g.mean() * 100.0), 1),
        "auroc": ext_auroc_pct,
        "auroc_ci": [round(ci_g["auroc"]["ci_lo"] * 100.0, 1), round(ci_g["auroc"]["ci_hi"] * 100.0, 1)],
        "auprc": round(ci_g["auprc"]["point"] * 100.0, 1),
        "internal_auroc": internal_auroc,
        "delta_auroc": delta_ext,
        "calibration_slope_raw": round(slope_raw, 2),
        "calibration_slope_cal": round(slope_cal, 2),
        "brier_raw": round(float(brier_score_loss(y_g, p_g_raw)), 3),
        "brier_cal": round(float(brier_score_loss(y_g, p_g_cal)), 3),
        "robustness_label": "good" if abs(delta_ext) <= 2.5 else "limited",
    }
    with open(os.path.join(RES_DIR, "external.json"), "w", encoding="utf-8") as f:
        json.dump(external, f, indent=2)
    print(f"[+] External 2011-2012 AUROC={ext_auroc_pct} (Delta={delta_ext:+.1f}), Slope(raw)={slope_raw:.2f}, Slope(cal)={slope_cal:.2f}, Brier(cal)={external['brier_cal']:.3f}")

    # 2. Ablation on internal 80/20 split
    tr_df = df[df["split_internal"] == "train"].reset_index(drop=True)
    te_df = df[df["split_internal"] == "test"].reset_index(drop=True)
    y_tr, y_te = tr_df["obstruction"].values, te_df["obstruction"].values

    ref_model = trained_models[best_name]
    p_ref = ref_model.predict_proba(te_df[T1_FEATURES])[:, 1]
    ref_auroc = float(roc_auc_score(y_te, p_ref))

    groups = {
        "remove_smoking": [c for c in T1_FEATURES if c not in {"smoking_status", "current_smoker", "ever_smoker", "pack_years"}],
        "remove_symptoms": [c for c in T1_FEATURES if c not in {"cough", "phlegm", "wheeze", "dyspnoea"}],
        "remove_demographics_bmi": [c for c in T1_FEATURES if c not in {"age", "female", "bmi"}],
        "include_bronch_emph": T1_FEATURES + ["prior_bronch_emph"],
    }
    abl_results = {"baseline_auroc": round(ref_auroc * 100.0, 1)}
    for gname, cols in groups.items():
        m = make_best_estimator_copy(best_name, trained_models)
        m.fit(tr_df[cols], y_tr)
        p_alt = m.predict_proba(te_df[cols])[:, 1]
        ci_alt, _ = bootstrap_binary_ci(y_te, p_alt, n_boot=1000, seed=42)
        d = paired_auroc_delta(y_te, p_ref, p_alt, n_boot=1000, seed=42)
        abl_results[gname] = {
            "auroc": round(ci_alt["auroc"]["point"] * 100.0, 1),
            "delta_auroc_pct_pts": round(d["delta"] * 100.0, 1),
            "delta_ci": [round(d["ci_lo"] * 100.0, 1), round(d["ci_hi"] * 100.0, 1)],
        }
        print(f"  Ablation {gname:24s}: AUROC={abl_results[gname]['auroc']:.1f} | Delta={abl_results[gname]['delta_auroc_pct_pts']:+.1f} {abl_results[gname]['delta_ci']}")

    # 3. Post-BD-only sensitivity analysis
    post_mask_tr = tr_df["obstruction_post_only"].notna()
    post_mask_te = te_df["obstruction_post_only"].notna()
    y_tr_post = tr_df.loc[post_mask_tr, "obstruction_post_only"].values.astype(int)
    y_te_post = te_df.loc[post_mask_te, "obstruction_post_only"].values.astype(int)

    # A) Evaluate frozen T1 model on confirmed post-BD test cases
    p_te_frozen = ref_model.predict_proba(te_df.loc[post_mask_te, T1_FEATURES])[:, 1]
    ci_frozen_post, _ = bootstrap_binary_ci(y_te_post, p_te_frozen, n_boot=1000, seed=42)

    # B) Retrain best model family strictly on post-BD-only labels
    m_post = make_best_estimator_copy(best_name, trained_models)
    m_post.fit(tr_df.loc[post_mask_tr, T1_FEATURES], y_tr_post)
    p_te_retrain = m_post.predict_proba(te_df.loc[post_mask_te, T1_FEATURES])[:, 1]
    ci_retrain_post, _ = bootstrap_binary_ci(y_te_post, p_te_retrain, n_boot=1000, seed=42)

    abl_results["post_bd_sensitivity"] = {
        "n_train": int(post_mask_tr.sum()),
        "n_test": int(post_mask_te.sum()),
        "n_test_pos": int(y_te_post.sum()),
        "test_prev_pct": round(float(y_te_post.mean() * 100.0), 1),
        "frozen_model_auroc": round(ci_frozen_post["auroc"]["point"] * 100.0, 1),
        "frozen_model_auroc_ci": [round(ci_frozen_post["auroc"]["ci_lo"] * 100.0, 1), round(ci_frozen_post["auroc"]["ci_hi"] * 100.0, 1)],
        "retrained_model_auroc": round(ci_retrain_post["auroc"]["point"] * 100.0, 1),
        "retrained_model_auroc_ci": [round(ci_retrain_post["auroc"]["ci_lo"] * 100.0, 1), round(ci_retrain_post["auroc"]["ci_hi"] * 100.0, 1)],
        "retrained_model_auprc": round(ci_retrain_post["auprc"]["point"] * 100.0, 1),
    }
    with open(os.path.join(RES_DIR, "ablation.json"), "w", encoding="utf-8") as f:
        json.dump(abl_results, f, indent=2)
    print("[+] Saved results/external.json & results/ablation.json")


if __name__ == "__main__":
    main()
