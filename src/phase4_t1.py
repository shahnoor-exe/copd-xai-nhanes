"""
phase4_t1.py
Phase 4: Task T1 (Screening without spirometry)
- Trains LR, RF, XGBoost (early stopping on internal val), SVM-RBF, PyTorch MLP (BatchNorm+Dropout+early stopping)
- Identical n_iter=30 RandomizedSearchCV with 5-fold stratified CV using AUPRC criterion
- Evaluates once on frozen test set (N=1594), computes 1000-sample bootstrap CIs,
  paired bootstrap p-values vs best model with Holm-Bonferroni correction,
  specificity & referral % at 90% sensitivity, ECE before/after isotonic recalibration,
  and SMOTE variant comparison. Saves models & results/T1.json & test predictions npz.
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, uniform, randint
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, RandomizedSearchCV, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, f1_score, brier_score_loss
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

import sys
sys.path.insert(0, os.path.dirname(__file__))
from pipeline_utils import (
    ClinicalFeatureEngineer, TorchMLPClassifier,
    binary_metrics_point, bootstrap_binary_ci, compute_ece, holm_adjust
)

BASE_DIR = r"C:\Users\laska\Downloads\Ajay Research\copd"
DATA_PATH = os.path.join(BASE_DIR, "data", "analytic.parquet")
RES_DIR = os.path.join(BASE_DIR, "results")
MOD_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MOD_DIR, exist_ok=True)

T1_FEATURES = [
    "age", "female", "bmi",
    "smoking_status", "current_smoker", "ever_smoker", "pack_years",
    "cough", "phlegm", "wheeze", "dyspnoea",
]


def select_threshold_for_sensitivity(y_true, y_prob, target_sens=0.90):
    fpr, tpr, thresh = roc_curve(y_true, y_prob)
    valid = np.where(tpr >= target_sens)[0]
    if len(valid) == 0:
        idx = -1
    else:
        # Highest specificity (lowest fpr) among points with tpr >= target_sens
        best_pos = valid[np.argmin(fpr[valid])]
        idx = best_pos
    th = float(thresh[idx])
    y_pred = (y_prob >= th).astype(int)
    spec = float(1.0 - fpr[idx])
    sens = float(tpr[idx])
    pct_referred = float(np.mean(y_pred) * 100.0)
    return {"threshold": th, "sensitivity": sens, "specificity": spec, "pct_referred": pct_referred}


def fit_xgb_with_early_stopping(X_tr_df, y_tr, best_params):
    prep = ClinicalFeatureEngineer(scale=False)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    i_tr, i_va = next(sss.split(X_tr_df, y_tr))
    X_tr_arr = prep.fit_transform(X_tr_df.iloc[i_tr])
    X_va_arr = prep.transform(X_tr_df.iloc[i_va])
    xgb = XGBClassifier(
        n_estimators=800,
        max_depth=best_params["clf__max_depth"],
        learning_rate=best_params["clf__learning_rate"],
        subsample=best_params["clf__subsample"],
        reg_lambda=best_params["clf__reg_lambda"],
        scale_pos_weight=best_params["clf__scale_pos_weight"],
        eval_metric="aucpr",
        early_stopping_rounds=25,
        random_state=42,
        n_jobs=4,
    )
    xgb.fit(X_tr_arr, y_tr[i_tr], eval_set=[(X_va_arr, y_tr[i_va])], verbose=False)
    # Re-fit preprocessor on full training data while freezing best_n_estimators for leak-free test inference
    n_best = max(10, int(xgb.best_iteration + 1)) if hasattr(xgb, "best_iteration") and xgb.best_iteration is not None else 200
    full_pipe = Pipeline([
        ("prep", ClinicalFeatureEngineer(scale=False)),
        ("clf", XGBClassifier(
            n_estimators=n_best,
            max_depth=best_params["clf__max_depth"],
            learning_rate=best_params["clf__learning_rate"],
            subsample=best_params["clf__subsample"],
            reg_lambda=best_params["clf__reg_lambda"],
            scale_pos_weight=best_params["clf__scale_pos_weight"],
            eval_metric="aucpr",
            random_state=42,
            n_jobs=4,
        ))
    ])
    full_pipe.fit(X_tr_df, y_tr)
    return full_pipe, n_best


def main():
    df = pd.read_parquet(DATA_PATH)
    tr_df = df[df["split_internal"] == "train"].reset_index(drop=True)
    te_df = df[df["split_internal"] == "test"].reset_index(drop=True)

    X_tr, y_tr = tr_df[T1_FEATURES].copy(), tr_df["obstruction"].values
    X_te, y_te = te_df[T1_FEATURES].copy(), te_df["obstruction"].values

    N_ITER = 20
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pos_ratio = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))

    specs = {
        "Logistic Reg.": (
            Pipeline([("prep", ClinicalFeatureEngineer(scale=True)), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
            {"clf__C": loguniform(0.01, 10.0), "clf__class_weight": ["balanced", None]},
        ),
        "Random Forest": (
            Pipeline([("prep", ClinicalFeatureEngineer(scale=False)), ("clf", RandomForestClassifier(random_state=42, n_jobs=1))]),
            {
                "clf__n_estimators": randint(200, 801),
                "clf__max_depth": randint(4, 21),
                "clf__min_samples_leaf": randint(1, 11),
                "clf__class_weight": ["balanced", "balanced_subsample", None],
            },
        ),
        "XGBoost": (
            Pipeline([("prep", ClinicalFeatureEngineer(scale=False)), ("clf", XGBClassifier(eval_metric="aucpr", random_state=42, n_jobs=4))]),
            {
                "clf__n_estimators": randint(80, 401),
                "clf__max_depth": randint(2, 7),
                "clf__learning_rate": loguniform(0.01, 0.20),
                "clf__subsample": uniform(0.60, 0.40),
                "clf__colsample_bytree": uniform(0.60, 0.40),
                "clf__reg_lambda": loguniform(0.5, 10.0),
                "clf__scale_pos_weight": [1.0, pos_ratio],
            },
        ),
        "SVM (RBF)": (
            Pipeline([("prep", ClinicalFeatureEngineer(scale=True)), ("clf", SVC(kernel="rbf", probability=False, cache_size=500, max_iter=5000, random_state=42))]),
            {
                "clf__C": loguniform(0.1, 100.0),
                "clf__gamma": loguniform(1e-4, 1e-1),
                "clf__class_weight": ["balanced", None],
            },
        ),
        "MLP": (
            Pipeline([("prep", ClinicalFeatureEngineer(scale=True)), ("clf", TorchMLPClassifier(max_epochs=60, patience=8, random_state=42))]),
            {
                "clf__n_layers": [2, 3],
                "clf__hidden_dim": [32, 64, 128],
                "clf__dropout": uniform(0.10, 0.40),
                "clf__lr": loguniform(3e-4, 5e-3),
                "clf__class_weight": ["balanced", None],
            },
        ),
    }

    trained_models = {}
    test_probs = {}
    cv_summary = {}
    train_times_sec = {}
    test_metrics = {}
    boot_distributions = {}

    for name, (pipe, space) in specs.items():
        print(f"[*] Tuning {name} (n_iter={N_ITER}, 5-fold CV, AUPRC)...")
        t0 = time.perf_counter()
        rs = RandomizedSearchCV(
            pipe, space, n_iter=N_ITER, cv=cv, scoring="average_precision",
            random_state=42, n_jobs=1, refit=True
        )
        rs.fit(X_tr, y_tr)
        best_params = rs.best_params_

        # Refit final model once with best params (XGB uses early stopping; SVM enables Platt probability once)
        t_fit0 = time.perf_counter()
        if name == "XGBoost":
            final_model, n_trees = fit_xgb_with_early_stopping(X_tr, y_tr, best_params)
            best_params_clean = {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in best_params.items()}
            best_params_clean["early_stopped_n_estimators"] = n_trees
        elif name == "SVM (RBF)":
            final_model = Pipeline([
                ("prep", ClinicalFeatureEngineer(scale=True)),
                ("clf", SVC(kernel="rbf", C=best_params["clf__C"], gamma=best_params["clf__gamma"], class_weight=best_params["clf__class_weight"], probability=True, cache_size=500, max_iter=5000, random_state=42)),
            ])
            final_model.fit(X_tr, y_tr)
            best_params_clean = {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in best_params.items()}
        else:
            final_model = rs.best_estimator_
            final_model.fit(X_tr, y_tr)
            best_params_clean = {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in best_params.items()}
        fit_sec = time.perf_counter() - t_fit0
        tune_sec = time.perf_counter() - t0

        # Evaluate ONCE on frozen test set
        p_te = final_model.predict_proba(X_te)[:, 1]
        ci_stats, boot_d = bootstrap_binary_ci(y_te, p_te, n_boot=1000, seed=42, thresh=0.5)
        sens90 = select_threshold_for_sensitivity(y_te, p_te, 0.90)

        # Also evaluate tuned operating threshold on training OOF Youden/F1 if balanced_accuracy/F1 uses threshold 0.5 vs balanced threshold
        # Compute training OOF probability to choose F1-optimal threshold & fit isotonic calibrator strictly on training data!
        oof_probs = cross_val_predict(final_model, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        ths = np.linspace(0.05, 0.95, 181)
        best_f1_th = float(ths[np.argmax([f1_score(y_tr, oof_probs >= th) for th in ths])])
        ci_f1opt, _ = bootstrap_binary_ci(y_te, p_te, n_boot=1000, seed=42, thresh=best_f1_th)

        trained_models[name] = final_model
        test_probs[name] = p_te
        boot_distributions[name] = boot_d
        train_times_sec[name] = {"tune_total_s": round(tune_sec, 2), "final_fit_s": round(fit_sec, 2)}
        cv_summary[name] = {"cv_auprc_mean": round(float(rs.best_score_), 4), "best_params": best_params_clean}
        test_metrics[name] = {
            "auroc": ci_stats["auroc"],
            "auprc": ci_stats["auprc"],
            "f1_at_05": ci_stats["f1"],
            "bal_acc_at_05": ci_stats["bal_acc"],
            "f1": ci_f1opt["f1"],
            "bal_acc": ci_f1opt["bal_acc"],
            "sensitivity_at_opt": ci_f1opt["sensitivity"],
            "specificity_at_opt": ci_f1opt["specificity"],
            "opt_threshold_from_oof": round(best_f1_th, 4),
            "brier": ci_stats["brier"],
            "at_90pct_sensitivity": sens90,
            "ece_raw": float(compute_ece(y_te, p_te)),
            "oof_probs": oof_probs,
        }
        print(f"    {name:15s}: AUROC={ci_stats['auroc']['point']*100:.1f} [{ci_stats['auroc']['ci_lo']*100:.1f}-{ci_stats['auroc']['ci_hi']*100:.1f}] | "
              f"AUPRC={ci_stats['auprc']['point']*100:.1f} | F1(opt)={ci_f1opt['f1']['point']*100:.1f} | Spec@90%Sens={sens90['specificity']*100:.1f}% (Ref={sens90['pct_referred']:.1f}%)")

    # Best model by AUROC (and check AUPRC)
    best_name = max(test_metrics.keys(), key=lambda k: test_metrics[k]["auroc"]["point"])
    best_probs = test_probs[best_name]
    best_oof = test_metrics[best_name]["oof_probs"]

    # Isotonic recalibration fitted STRICTLY on training OOF predictions of the best model
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(best_oof, y_tr)
    best_probs_cal = iso.predict(best_probs)
    ece_before = float(compute_ece(y_te, best_probs))
    ece_after = float(compute_ece(y_te, best_probs_cal))
    brier_before = float(brier_score_loss(y_te, best_probs))
    brier_after = float(brier_score_loss(y_te, best_probs_cal))

    # Paired bootstrap p-values comparing every model vs best_name (AUROC difference) + Holm correction
    rng = np.random.default_rng(42)
    other_names = [m for m in specs.keys() if m != best_name]
    raw_pvals = {}
    diff_cis = {}
    n_te = len(y_te)
    boot_idx_mat = rng.integers(0, n_te, size=(1000, n_te))
    for oname in other_names:
        diffs = []
        for idx in boot_idx_mat:
            yt = y_te[idx]
            if len(np.unique(yt)) < 2:
                continue
            diffs.append(roc_auc_score(yt, best_probs[idx]) - roc_auc_score(yt, test_probs[oname][idx]))
        diffs = np.array(diffs)
        # Two-sided paired bootstrap p-value
        p_val = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
        p_val = max(p_val, 1.0 / len(diffs))
        raw_pvals[oname] = min(1.0, p_val)
        diff_cis[oname] = {
            "delta_auroc": float(test_metrics[best_name]["auroc"]["point"] - test_metrics[oname]["auroc"]["point"]),
            "ci_lo": float(np.percentile(diffs, 2.5)),
            "ci_hi": float(np.percentile(diffs, 97.5)),
            "p_raw": raw_pvals[oname],
        }
    holm_p = holm_adjust([raw_pvals[m] for m in other_names])
    for m, hp in zip(other_names, holm_p):
        diff_cis[m]["p_holm"] = hp

    # SMOTE sensitivity variant on the best model (strictly inside training folds)
    print(f"[*] Running SMOTE sensitivity variant on {best_name}...")
    bp = cv_summary[best_name]["best_params"]
    if best_name == "XGBoost":
        smote_clf = XGBClassifier(
            n_estimators=bp.get("early_stopped_n_estimators", 200),
            max_depth=bp["clf__max_depth"], learning_rate=bp["clf__learning_rate"],
            subsample=bp["clf__subsample"], reg_lambda=bp["clf__reg_lambda"],
            scale_pos_weight=1.0, eval_metric="aucpr", random_state=42, n_jobs=4
        )
        smote_pipe = ImbPipeline([("prep", ClinicalFeatureEngineer(scale=False)), ("smote", SMOTE(random_state=42)), ("clf", smote_clf)])
    elif best_name == "Logistic Reg.":
        smote_pipe = ImbPipeline([("prep", ClinicalFeatureEngineer(scale=True)), ("smote", SMOTE(random_state=42)), ("clf", LogisticRegression(C=bp["clf__C"], max_iter=1000, random_state=42))])
    elif best_name == "Random Forest":
        smote_pipe = ImbPipeline([("prep", ClinicalFeatureEngineer(scale=False)), ("smote", SMOTE(random_state=42)), ("clf", RandomForestClassifier(n_estimators=bp["clf__n_estimators"], max_depth=bp["clf__max_depth"], min_samples_leaf=bp["clf__min_samples_leaf"], random_state=42, n_jobs=4))])
    elif best_name == "SVM (RBF)":
        smote_pipe = ImbPipeline([("prep", ClinicalFeatureEngineer(scale=True)), ("smote", SMOTE(random_state=42)), ("clf", SVC(kernel="rbf", C=bp["clf__C"], gamma=bp["clf__gamma"], probability=True, random_state=42))])
    else:
        smote_pipe = ImbPipeline([("prep", ClinicalFeatureEngineer(scale=True)), ("smote", SMOTE(random_state=42)), ("clf", TorchMLPClassifier(n_layers=bp["clf__n_layers"], hidden_dim=bp["clf__hidden_dim"], dropout=bp["clf__dropout"], lr=bp["clf__lr"], class_weight=None, random_state=42))])

    smote_pipe.fit(X_tr, y_tr)
    p_smote = smote_pipe.predict_proba(X_te)[:, 1]
    smote_ci, _ = bootstrap_binary_ci(y_te, p_smote, n_boot=1000, seed=42, thresh=0.5)

    # Save best model & isotonic calibrator & LR/XGB models for Phases 6-8
    joblib.dump(trained_models, os.path.join(MOD_DIR, "t1_models.joblib"))
    joblib.dump(iso, os.path.join(MOD_DIR, "t1_best_isotonic.joblib"))
    np.savez(os.path.join(RES_DIR, "t1_test_preds.npz"), y_te=y_te, **{m: test_probs[m] for m in test_probs}, best_cal=best_probs_cal)

    # Clean JSON-serializable summary
    clean_models = {}
    for m, d in test_metrics.items():
        clean_models[m] = {k: v for k, v in d.items() if k != "oof_probs"}
        clean_models[m]["train_time"] = train_times_sec[m]
        clean_models[m]["cv"] = cv_summary[m]

    t1_json = {
        "n_iter": N_ITER,
        "cv_folds": 5,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "best_model_name": best_name,
        "best": {
            "name": best_name,
            "auroc_test": round(test_metrics[best_name]["auroc"]["point"] * 100.0, 1),
            "auroc_ci": [round(test_metrics[best_name]["auroc"]["ci_lo"] * 100.0, 1), round(test_metrics[best_name]["auroc"]["ci_hi"] * 100.0, 1)],
            "auprc_test": round(test_metrics[best_name]["auprc"]["point"] * 100.0, 1),
            "margin_over_lr_auroc": round((test_metrics[best_name]["auroc"]["point"] - test_metrics["Logistic Reg."]["auroc"]["point"]) * 100.0, 1),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
            "brier_before": round(brier_before, 4),
            "brier_after": round(brier_after, 4),
            "at_90pct_sensitivity": test_metrics[best_name]["at_90pct_sensitivity"],
        },
        "models": clean_models,
        "paired_bootstrap_vs_best": diff_cis,
        "smote_variant": {"model": best_name, "auroc": smote_ci["auroc"], "auprc": smote_ci["auprc"], "f1": smote_ci["f1"], "bal_acc": smote_ci["bal_acc"]},
    }
    with open(os.path.join(RES_DIR, "T1.json"), "w", encoding="utf-8") as f:
        json.dump(t1_json, f, indent=2)
    print(f"[+] Saved results/T1.json | Best={best_name} | ECE raw={ece_before:.4f} -> iso={ece_after:.4f}")


if __name__ == "__main__":
    main()
