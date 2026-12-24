"""
phase8_timing_and_plots.py
Phase 8:
1. Measures per-patient inference latency (ms) and SHAP latency for T1 models -> results/timing.json
2. Plots Fig. 3 (ROC + PR with 95% bootstrap bands + Reliability curve pre/post isotonic) at 600 DPI
3. Plots Fig. 4 (Normalized Confusion Matrix for T3a GOLD grading) at 600 DPI
4. Starts Streamlit app.py temporarily, captures 2x zoom screenshot via Playwright -> fig2_streamlit_cds.png
"""

import os
import sys
import time
import json
import joblib
import subprocess
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.calibration import calibration_curve
from playwright.sync_api import sync_playwright

BASE_DIR = r"C:\Users\laska\Downloads\Ajay Research\copd"
DATA_PATH = os.path.join(BASE_DIR, "data", "analytic.parquet")
RES_DIR = os.path.join(BASE_DIR, "results")
MOD_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

T1_FEATURES = ["age", "female", "bmi", "smoking_status", "current_smoker", "ever_smoker", "pack_years", "cough", "phlegm", "wheeze", "dyspnoea"]


def benchmark_timing():
    df = pd.read_parquet(DATA_PATH)
    te_df = df[df["split_internal"] == "test"].reset_index(drop=True)
    with open(os.path.join(RES_DIR, "T1.json"), "r") as f:
        t1_info = json.load(f)
    trained_models = joblib.load(os.path.join(MOD_DIR, "t1_models.joblib"))
    iso = joblib.load(os.path.join(MOD_DIR, "t1_best_isotonic.joblib"))

    one_row = te_df[T1_FEATURES].iloc[[0]].copy()
    best_name = t1_info["best_model_name"]

    timing = {"models": {}}
    for mname, model in trained_models.items():
        # Warm-up
        _ = model.predict_proba(one_row)
        t0 = time.perf_counter()
        n_reps = 200
        for _ in range(n_reps):
            _ = model.predict_proba(one_row)
        ms_per_patient = ((time.perf_counter() - t0) / n_reps) * 1000.0
        timing["models"][mname] = {
            "train_final_s": t1_info["models"][mname]["train_time"]["final_fit_s"],
            "tune_total_s": t1_info["models"][mname]["train_time"]["tune_total_s"],
            "inference_ms_per_patient": round(ms_per_patient, 2),
        }

    timing["best_model"] = best_name
    timing["best_train_s"] = timing["models"][best_name]["train_final_s"]
    timing["best_inference_ms"] = timing["models"][best_name]["inference_ms_per_patient"]
    with open(os.path.join(RES_DIR, "timing.json"), "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    print(f"[+] Saved results/timing.json | Best={best_name}: train={timing['best_train_s']} s, infer={timing['best_inference_ms']} ms/patient")


def plot_fig3_roc_pr_cal():
    preds = np.load(os.path.join(RES_DIR, "t1_test_preds.npz"))
    with open(os.path.join(RES_DIR, "T1.json"), "r") as f:
        t1_info = json.load(f)
    y_te = preds["y_te"]
    best_name = t1_info["best_model_name"]
    best_cal = preds["best_cal"]

    model_order = ["Logistic Reg.", "Random Forest", "XGBoost", "SVM (RBF)", "MLP"]
    colors = {
        "Logistic Reg.": "#4A5568",
        "Random Forest": "#1B6B4A",
        "XGBoost": "#1E4E8C",
        "SVM (RBF)": "#B7791F",
        "MLP": "#6B46C1",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    # Bootstrap grid for bands of best model
    rng = np.random.default_rng(42)
    fpr_grid = np.linspace(0, 1, 200)
    rec_grid = np.linspace(0.01, 1, 200)
    best_p = preds[best_name]
    tpr_boots, prec_boots = [], []
    n = len(y_te)
    for _ in range(400):
        idx = rng.integers(0, n, size=n)
        yt = y_te[idx]
        if len(np.unique(yt)) < 2:
            continue
        f_b, t_b, _ = roc_curve(yt, best_p[idx])
        tpr_boots.append(np.interp(fpr_grid, f_b, t_b))
        pr_b, rc_b, _ = precision_recall_curve(yt, best_p[idx])
        # rc_b is descending -> sort ascending
        ord_i = np.argsort(rc_b)
        prec_boots.append(np.interp(rec_grid, rc_b[ord_i], pr_b[ord_i]))

    # Panel (a): ROC
    ax = axes[0]
    for m in model_order:
        p = preds[m]
        fpr, tpr, _ = roc_curve(y_te, p)
        val = auc(fpr, tpr) * 100.0
        lw = 2.4 if m == best_name else 1.5
        ls = "-" if m == best_name else "--"
        ax.plot(fpr, tpr, color=colors[m], lw=lw, ls=ls, label=f"{m} ({val:.1f}%)")
    lo_t, hi_t = np.percentile(tpr_boots, [2.5, 97.5], axis=0)
    ax.fill_between(fpr_grid, lo_t, hi_t, color=colors[best_name], alpha=0.14, label=f"{best_name} 95% CI")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.7)
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=9.5)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=9.5)
    ax.set_title("(a) ROC Curves (Screening, T1)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax.grid(alpha=0.25, ls="--")

    # Panel (b): PR
    ax = axes[1]
    prev = float(np.mean(y_te))
    for m in model_order:
        p = preds[m]
        pr, rc, _ = precision_recall_curve(y_te, p)
        ap = average_precision_score(y_te, p) * 100.0
        lw = 2.4 if m == best_name else 1.5
        ls = "-" if m == best_name else "--"
        ax.plot(rc, pr, color=colors[m], lw=lw, ls=ls, label=f"{m} ({ap:.1f}%)")
    lo_p, hi_p = np.percentile(prec_boots, [2.5, 97.5], axis=0)
    ax.fill_between(rec_grid, lo_p, hi_p, color=colors[best_name], alpha=0.14)
    ax.axhline(prev, color="gray", ls=":", lw=1.0, label=f"Baseline prevalence ({prev*100:.1f}%)")
    ax.set_xlabel("Recall (Sensitivity)", fontsize=9.5)
    ax.set_ylabel("Precision (PPV)", fontsize=9.5)
    ax.set_title("(b) Precision–Recall Curves (T1)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.grid(alpha=0.25, ls="--")

    # Panel (c): Reliability curve (raw vs isotonic)
    ax = axes[2]
    pt_raw, pp_raw = calibration_curve(y_te, best_p, n_bins=10, strategy="uniform")
    pt_cal, pp_cal = calibration_curve(y_te, best_cal, n_bins=10, strategy="uniform")
    ece_b = t1_info["best"]["ece_before"]
    ece_a = t1_info["best"]["ece_after"]
    ax.plot([0, 1], [0, 1], "k:", lw=1.1, label="Perfect calibration")
    ax.plot(pp_raw, pt_raw, "s--", color="#C0392B", lw=1.7, ms=5, label=f"{best_name} raw (ECE={ece_b:.3f})")
    ax.plot(pp_cal, pt_cal, "o-", color="#1E4E8C", lw=2.2, ms=5.5, label=f"Isotonic recalibrated (ECE={ece_a:.3f})")
    ax.set_xlabel("Mean Predicted Probability", fontsize=9.5)
    ax.set_ylabel("Observed Obstruction Fraction", fontsize=9.5)
    ax.set_title("(c) Reliability Curve (Pre/Post Calibration)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(alpha=0.25, ls="--")

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig3_roc_pr_cal_600dpi.png")
    plt.savefig(out_p, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved {out_p}")


def plot_fig4_cm():
    with open(os.path.join(RES_DIR, "severity.json"), "r") as f:
        sev = json.load(f)
    best_t3 = sev["best_T3"]["name"]
    cm = np.array(sev["best_T3"]["confusion_matrix"], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1.0)) * 100.0

    labels = ["GOLD 1\n(Mild)", "GOLD 2\n(Moderate)", "GOLD 3\n(Severe)", "GOLD 4\n(Very Severe)"]
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalised Recall (%)", fontsize=9.5)

    for i in range(4):
        for j in range(4):
            cnt = int(cm[i, j])
            pct = cm_norm[i, j]
            col = "white" if pct > 55 else "#1A202C"
            ax.text(j, i, f"{pct:.1f}%\n(n={cnt})", ha="center", va="center", color=col, fontsize=9.5, fontweight="bold" if i == j else "normal")

    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted GOLD Grade", fontsize=10, fontweight="bold")
    ax.set_ylabel("True GOLD Grade", fontsize=10, fontweight="bold")
    ax.set_title(f"Task T3a Severity Confusion Matrix ({best_t3}, Test n={sev['n_test']})", fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig4_confusion_matrix_600dpi.png")
    plt.savefig(out_p, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved {out_p}")


def capture_fig2_streamlit():
    app_path = os.path.join(BASE_DIR, "app.py")
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", app_path, "--server.port=8512", "--server.headless=true", "--browser.gatherUsageStats=false"],
        cwd=BASE_DIR,
    )
    try:
        # Poll until server responds
        for _ in range(30):
            try:
                urllib.request.urlopen("http://localhost:8512", timeout=2)
                break
            except Exception:
                time.sleep(1)

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1380, "height": 1120}, device_scale_factor=2)
            page.goto("http://localhost:8512", wait_until="networkidle")
            # Wait for SHAP waterfall img or metric to render
            page.wait_for_selector("text=Calibrated Obstruction Risk", timeout=30000)
            time.sleep(4)
            out_p = os.path.join(FIG_DIR, "fig2_streamlit_cds.png")
            page.screenshot(path=out_p, full_page=True)
            browser.close()
            print(f"[+] Captured Streamlit 2x screenshot: {out_p}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main():
    benchmark_timing()
    plot_fig3_roc_pr_cal()
    plot_fig4_cm()
    capture_fig2_streamlit()


if __name__ == "__main__":
    main()
