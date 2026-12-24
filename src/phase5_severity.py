"""
phase5_severity.py
Phase 5: Severity classification (GOLD 1-4 among obstructed participants)
- T2 (Full PFT: clinical + FVC%pred + FEV1, FVC, FEV1/FVC, FEV1%pred) -> RF & XGBoost sanity check (~100%)
- T3a (Reduced with FVC%pred, NO FEV1 / FEV1/FVC / FEV1%pred) -> RF, XGBoost, PyTorch MLP
- T3b (Clinical only, NO FVC%pred and NO spirometry) -> RF, XGBoost, PyTorch MLP (leakage-sensitivity check)
Outputs results/severity.json and normalized confusion matrix array for Fig. 4.
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform, loguniform
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, recall_score, confusion_matrix
from xgboost import XGBClassifier

import sys
sys.path.insert(0, os.path.dirname(__file__))
from pipeline_utils import ClinicalFeatureEngineer, TorchMLPClassifier

BASE_DIR = r"C:\Users\laska\Downloads\Ajay Research\copd"
DATA_PATH = os.path.join(BASE_DIR, "data", "analytic.parquet")
RES_DIR = os.path.join(BASE_DIR, "results")

BASE_CLIN = ["age", "female", "bmi", "smoking_status", "current_smoker", "ever_smoker", "pack_years", "cough", "phlegm", "wheeze", "dyspnoea"]
T2_COLS = BASE_CLIN + ["fvc_pct_pred", "fev1_L", "fvc_L", "fev1_fvc_ratio", "fev1_pct_pred"]
T3A_COLS = BASE_CLIN + ["fvc_pct_pred"]
T3B_COLS = list(BASE_CLIN)


def bootstrap_multiclass(y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s, qwks = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        accs.append(accuracy_score(yt, yp))
        f1s.append(f1_score(yt, yp, average="macro", zero_division=0))
        qwks.append(cohen_kappa_score(yt, yp, weights="quadratic", labels=[0, 1, 2, 3]))
    pt_acc = float(accuracy_score(y_true, y_pred))
    pt_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    pt_qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=[0, 1, 2, 3]))
    return {
        "accuracy": {"point": pt_acc, "ci_lo": float(np.percentile(accs, 2.5)), "ci_hi": float(np.percentile(accs, 97.5))},
        "macro_f1": {"point": pt_f1, "ci_lo": float(np.percentile(f1s, 2.5)), "ci_hi": float(np.percentile(f1s, 97.5))},
        "qwk": {"point": pt_qwk, "ci_lo": float(np.percentile(qwks, 2.5)), "ci_hi": float(np.percentile(qwks, 97.5))},
    }


def eval_task(tr_df, te_df, cols, task_label, n_iter=20):
    X_tr, y_tr = tr_df[cols].copy(), (tr_df["gold_grade"].values - 1).astype(int)
    X_te, y_te = te_df[cols].copy(), (te_df["gold_grade"].values - 1).astype(int)

    # Note: GOLD 4 has 2 examples in train, so StratifiedKFold(n_splits=2) ensures every fold sees GOLD 4
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)

    specs = {
        "Random Forest": (
            Pipeline([("prep", ClinicalFeatureEngineer(scale=False)), ("clf", RandomForestClassifier(random_state=42, n_jobs=1))]),
            {"clf__n_estimators": randint(200, 601), "clf__max_depth": randint(4, 18), "clf__min_samples_leaf": randint(1, 8), "clf__class_weight": ["balanced", "balanced_subsample", None]},
        ),
        "XGBoost": (
            Pipeline([("prep", ClinicalFeatureEngineer(scale=False)), ("clf", XGBClassifier(n_estimators=250, objective="multi:softprob", num_class=4, eval_metric="mlogloss", random_state=42, n_jobs=4))]),
            {"clf__max_depth": randint(3, 8), "clf__learning_rate": loguniform(0.01, 0.25), "clf__subsample": uniform(0.6, 0.4), "clf__reg_lambda": loguniform(0.1, 10.0)},
        ),
    }
    if task_label in ("T3a", "T3b"):
        specs["MLP"] = (
            Pipeline([("prep", ClinicalFeatureEngineer(scale=True)), ("clf", TorchMLPClassifier(max_epochs=80, random_state=42))]),
            {"clf__n_layers": [2, 3], "clf__hidden_dim": [32, 64, 128], "clf__dropout": uniform(0.1, 0.4), "clf__lr": loguniform(3e-4, 5e-3), "clf__class_weight": ["balanced", None]},
        )

    res = {}
    cm_store = {}
    for name, (pipe, space) in specs.items():
        it = n_iter if task_label != "T2" else 10
        rs = RandomizedSearchCV(pipe, space, n_iter=it, cv=cv, scoring="f1_macro", random_state=42, n_jobs=1, refit=True)
        rs.fit(X_tr, y_tr)
        best = rs.best_estimator_
        y_pred = best.predict(X_te)
        bm = bootstrap_multiclass(y_te, y_pred, n_boot=1000, seed=42)
        cm = confusion_matrix(y_te, y_pred, labels=[0, 1, 2, 3])
        rec_per_class = recall_score(y_te, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
        res[name] = {
            "accuracy": bm["accuracy"],
            "macro_f1": bm["macro_f1"],
            "qwk": bm["qwk"],
            "per_class_recall": [round(float(x * 100.0), 1) for x in rec_per_class],
            "confusion_matrix": cm.tolist(),
        }
        cm_store[name] = cm
        print(f"  [{task_label}] {name:14s}: Acc={bm['accuracy']['point']*100:.1f}% | MacroF1={bm['macro_f1']['point']:.2f} | QWK={bm['qwk']['point']:.2f} | Recall%={res[name]['per_class_recall']}")
    return res


def main():
    df = pd.read_parquet(DATA_PATH)
    obs = df[df["obstruction"] == 1].copy()
    tr_df = obs[obs["split_internal"] == "train"].reset_index(drop=True)
    te_df = obs[obs["split_internal"] == "test"].reset_index(drop=True)

    # Leakage assertions
    assert not (set(T3A_COLS) & {"fev1_L", "fev1_fvc_ratio", "fev1_pct_pred"})
    assert not (set(T3B_COLS) & {"fvc_pct_pred", "fev1_L", "fvc_L", "fev1_fvc_ratio", "fev1_pct_pred"})

    print(f"[*] Running Phase 5 Severity Classification (train={len(tr_df)}, test={len(te_df)})")
    t2_res = eval_task(tr_df, te_df, T2_COLS, "T2")
    t3a_res = eval_task(tr_df, te_df, T3A_COLS, "T3a")
    t3b_res = eval_task(tr_df, te_df, T3B_COLS, "T3b")

    best_t2 = max(t2_res.keys(), key=lambda k: t2_res[k]["accuracy"]["point"])
    best_t3a = max(t3a_res.keys(), key=lambda k: t3a_res[k]["qwk"]["point"])
    best_t3b = max(t3b_res.keys(), key=lambda k: t3b_res[k]["qwk"]["point"])

    # Determine most confused adjacent grades in best T3a model
    cm_best = np.array(t3a_res[best_t3a]["confusion_matrix"])
    adj_pairs = [
        ("GOLD 1 vs. 2", int(cm_best[0, 1] + cm_best[1, 0])),
        ("GOLD 2 vs. 3", int(cm_best[1, 2] + cm_best[2, 1])),
        ("GOLD 3 vs. 4", int(cm_best[2, 3] + cm_best[3, 2])),
    ]
    most_confused = max(adj_pairs, key=lambda x: x[1])[0]
    non_adj_errors = int(cm_best.sum() - np.trace(cm_best) - sum(x[1] for x in adj_pairs))

    sev = {
        "n_train": int(len(tr_df)),
        "n_test": int(len(te_df)),
        "test_grade_counts": {str(g): int((te_df["gold_grade"] == g).sum()) for g in [1, 2, 3, 4]},
        "T2": t2_res,
        "T3a_with_FVC": t3a_res,
        "T3b_no_FVC": t3b_res,
        "best_T2": best_t2,
        "best_T3": {
            "name": best_t3a,
            "accuracy_pct": round(t3a_res[best_t3a]["accuracy"]["point"] * 100.0, 1),
            "macro_f1": round(t3a_res[best_t3a]["macro_f1"]["point"], 2),
            "qwk": round(t3a_res[best_t3a]["qwk"]["point"], 2),
            "qwk_ci": [round(t3a_res[best_t3a]["qwk"]["ci_lo"], 2), round(t3a_res[best_t3a]["qwk"]["ci_hi"], 2)],
            "per_class_recall_pct": t3a_res[best_t3a]["per_class_recall"],
            "confusion_matrix": t3a_res[best_t3a]["confusion_matrix"],
            "most_confused_adjacent": most_confused,
            "non_adjacent_errors": non_adj_errors,
            "adjacent_errors": adj_pairs,
        },
        "best_T3b_no_FVC": {
            "name": best_t3b,
            "accuracy_pct": round(t3b_res[best_t3b]["accuracy"]["point"] * 100.0, 1),
            "macro_f1": round(t3b_res[best_t3b]["macro_f1"]["point"], 2),
            "qwk": round(t3b_res[best_t3b]["qwk"]["point"], 2),
            "qwk_ci": [round(t3b_res[best_t3b]["qwk"]["ci_lo"], 2), round(t3b_res[best_t3b]["qwk"]["ci_hi"], 2)],
        },
    }
    with open(os.path.join(RES_DIR, "severity.json"), "w", encoding="utf-8") as f:
        json.dump(sev, f, indent=2)
    print(f"[+] Saved results/severity.json | Best T3a={best_t3a} (QWK={sev['best_T3']['qwk']}) | Best T3b={best_t3b} (QWK={sev['best_T3b_no_FVC']['qwk']})")


if __name__ == "__main__":
    main()
