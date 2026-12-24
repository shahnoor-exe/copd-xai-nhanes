# Explainable COPD Screening & GOLD Severity Classification (NHANES 2007–2012)

Reproducible code, leakage audit, and Streamlit clinical decision-support prototype for:
> *An Explainable AI-Driven Multimodal Framework for Early Detection and Severity Classification of Chronic Obstructive Pulmonary Disease Using Clinical and Pulmonary Function Data*

## Repository Contents
- `src/phase1_to_3_prepare.py`: NHANES 2007–2012 (`DEMO`, `BMX`, `SMQ`, `RDQ`, `CDQ`, `MCQ`, `SPX` for cycles E, F, G) acquisition, ATS spirometry quality filtering (`N = 7,966`), Hankinson (1999) NHANES III % predicted calculation, participant-level 80/20 and cross-cycle (2007–2010 -> 2011–2012) splitting, and leakage audit (`results/feature_audit.csv`).
- `src/pipeline_utils.py`: Fold-contained `ClinicalFeatureEngineer`, PyTorch `TorchMLPClassifier`, bootstrap CI, calibration ECE, and Holm–Bonferroni helpers.
- `src/phase4_t1.py`: Task T1 screening (`Logistic Reg.`, `Random Forest`, `XGBoost`, `SVM (RBF)`, `PyTorch MLP`), 5-fold CV AUPRC tuning (`n_iter=20`), OOF isotonic calibration, paired bootstrap tests, and SMOTE sensitivity (`results/T1.json`).
- `src/phase5_severity.py`: Multiclass GOLD 1–4 severity grading across `T2` (full PFT sanity check), `T3a` (with `FVC % pred`), and `T3b` (clinical-only, no spirometry) (`results/severity.json`).
- `src/phase6_external_ablation.py`: 2011–2012 cross-cycle external validation (`results/external.json`), feature-group ablations, and post-bronchodilator-only label sensitivity (`results/ablation.json`).
- `src/phase7_xai.py`: Global/local SHAP (`TreeExplainer`), LIME agreement (`n = 200`), and 100-bootstrap rank stability (`results/xai.json`).
- `src/phase8_timing_and_plots.py`: Timing benchmarks (`results/timing.json`) and 600 DPI / 2× figure generation.
- `src/render_mermaid_600dpi.py`: Generates balanced 600 DPI workflow and leakage-audit diagrams (`Fig. 1`, `Fig. 6`).
- `app.py`: Interactive Streamlit clinical decision-support research prototype.
- `env.txt`: Exact Python 3.13.14 package versions (`pip freeze`).

## Data Redistribution Notice
Raw NHANES public-use `.XPT` files are **not** redistributed in this repository; running `python src/phase1_to_3_prepare.py` downloads them directly from the official CDC NCHS endpoints.

*Disclaimer: Research prototype only — not for autonomous clinical diagnosis.*
