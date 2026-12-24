"""
phase1_to_3_prepare.py
Phases 1-3:
1. Build analytic cohort from NHANES 2007-2012 (cycles E, F, G) DEMO, BMX, SMQ, RDQ, CDQ, MCQ, SPX.
   - Adults 40-79 years with acceptable pre-BD spirometry (SPXNSTAT==1, grades A-C) and standing height (BMXHT)
     for Hankinson (1999) reference equations. One row per SEQN.
2. Compute obstruction labels (post-BD if available, else pre-BD) and post-BD-only sensitivity labels,
   Hankinson (1999) FEV1 % pred & FVC % pred, and GOLD grades 1-4.
3. Build T1, T2, T3a, T3b feature sets and assert zero label leakage. Output results/feature_audit.csv & results/cohort.json.
4. Create participant-level stratified 80/20 split (seed=42) and cross-cycle split (train E+F 2007-2010, test G 2011-2012),
   and save data/analytic.parquet + data/splits.json + env.txt.
"""

import os
import json
import subprocess
import numpy as np
import pandas as pd
import rdata

BASE_DIR = r"C:\Users\laska\Downloads\Ajay Research\copd"
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
RSPIRO_RDA = r"C:\Users\laska\.gemini\antigravity\brain\4eaa071e-8b7e-4ad1-bd63-ab60d630c3a1\scratch\rspiro_sysdata.rda"

CYCLES = [("E", "2007-2008"), ("F", "2009-2010"), ("G", "2011-2012")]
FILES = ["DEMO", "BMX", "SMQ", "RDQ", "CDQ", "MCQ", "SPX"]


def clean_sas_zero(s: pd.Series) -> pd.Series:
    return s.where(s.isna() | (s.abs() >= 1e-12), 0.0)


def map_yes_no(s: pd.Series) -> pd.Series:
    # NHANES standard: 1=Yes, 2=No, 7=Refused, 9=Don't know -> NaN
    out = pd.Series(np.nan, index=s.index, dtype=float)
    out[s == 1] = 1.0
    out[s == 2] = 0.0
    return out


def compute_hankinson_pred(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    parsed = rdata.parser.parse_file(RSPIRO_RDA)
    conv = rdata.conversion.convert(parsed)
    nh = conv["NHtb45"]
    adult = nh[(nh["param"].isin(["FEV1", "FVC"])) & (~nh["under20"])].copy()

    # Map NHANES RIDRETH1 -> Hankinson ethnicity (1=White/Other, 2=Black, 3=MexAm)
    eth_map = {3: 1, 4: 2, 1: 3, 2: 1, 5: 1}
    eth = df["RIDRETH1"].map(eth_map).fillna(1).astype(int).values
    sex = df["RIAGENDR"].astype(int).values
    age = df["RIDAGEYR"].astype(float).values
    ht2 = (df["BMXHT"].astype(float).values) ** 2

    pred_fev1 = np.full(len(df), np.nan)
    pred_fvc = np.full(len(df), np.nan)
    for (p_name, sx, et), grp in adult.groupby(["param", "sex", "ethnicity"]):
        row = grp.iloc[0]
        val = float(row["intercept"]) + float(row["age"]) * age + float(row["age2"]) * (age ** 2) + float(row["HtPRD"]) * ht2
        mask = (sex == int(sx)) & (eth == int(et))
        if p_name == "FEV1":
            pred_fev1[mask] = val[mask]
        else:
            pred_fvc[mask] = val[mask]
    return pred_fev1, pred_fvc


def main():
    # Log environment to env.txt
    env_out = subprocess.check_output(["pip", "freeze"], text=True)
    with open(os.path.join(BASE_DIR, "env.txt"), "w", encoding="utf-8") as ef:
        ef.write(env_out)

    dfs = []
    for suffix, label in CYCLES:
        merged = None
        for prefix in FILES:
            df = pd.read_sas(os.path.join(RAW_DIR, f"{prefix}_{suffix}.xpt"), format="xport")
            for col in df.select_dtypes([object]).columns:
                df[col] = df[col].apply(lambda x: x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, bytearray)) else x)
            if merged is None:
                merged = df
            else:
                overlap = [c for c in df.columns if c != "SEQN" and c in merged.columns]
                if overlap:
                    df = df.drop(columns=overlap)
                merged = merged.merge(df, on="SEQN", how="left")
        merged["cycle"] = suffix
        merged["cycle_years"] = label
        dfs.append(merged)

    raw = pd.concat(dfs, ignore_index=True)
    assert raw["SEQN"].is_unique, "Duplicate SEQN!"

    # Adults 40-79
    ad = raw[(raw["RIDAGEYR"] >= 40) & (raw["RIDAGEYR"] <= 79)].copy()
    n_adults_40_79 = int(len(ad))

    # Acceptable pre-BD spirometry (SPXNSTAT==1, grades A/B/C) & standing height available
    sp_ok = (
        (ad["SPXNSTAT"] == 1)
        & ad["SPXNQFVC"].isin(["A", "B", "C"])
        & ad["SPXNQFV1"].isin(["A", "B", "C"])
        & ad["SPXNFEV1"].notna() & (ad["SPXNFEV1"] > 0)
        & ad["SPXNFVC"].notna() & (ad["SPXNFVC"] > 0)
    )
    ad_sp = ad[sp_ok].copy()
    n_acceptable_spiro = int(len(ad_sp))

    # Restrict to valid height for Hankinson equations & implausible height checks
    ad_sp = ad_sp[ad_sp["BMXHT"].notna() & (ad_sp["BMXHT"] >= 100.0) & (ad_sp["BMXHT"] <= 230.0)].copy().reset_index(drop=True)
    N = int(len(ad_sp))

    # Clean SAS zeros
    for c in ["SMD030", "SMD055", "SMD057", "SMD641", "SMD650", "SMQ050Q"]:
        if c in ad_sp.columns:
            ad_sp[c] = clean_sas_zero(ad_sp[c])

    # Clinical predictors
    out = pd.DataFrame()
    out["SEQN"] = ad_sp["SEQN"].astype(int)
    out["cycle"] = ad_sp["cycle"]
    out["cycle_years"] = ad_sp["cycle_years"]
    out["age"] = ad_sp["RIDAGEYR"].astype(float)
    out["female"] = (ad_sp["RIAGENDR"] == 2).astype(int)
    out["sex_code"] = ad_sp["RIAGENDR"].astype(int)
    out["race_eth"] = ad_sp["RIDRETH1"].astype(int)
    out["height_cm"] = ad_sp["BMXHT"].astype(float)
    out["weight_kg"] = ad_sp["BMXWT"].where((ad_sp["BMXWT"] >= 25.0) & (ad_sp["BMXWT"] <= 300.0))
    out["bmi"] = ad_sp["BMXBMI"].where((ad_sp["BMXBMI"] >= 10.0) & (ad_sp["BMXBMI"] <= 90.0))

    # Smoking (skip-pattern rules)
    smq020 = ad_sp["SMQ020"]
    smq040 = ad_sp["SMQ040"]
    smoking_status = pd.Series(np.nan, index=ad_sp.index, dtype=float)  # 0=Never, 1=Former, 2=Current
    smoking_status[smq020 == 2] = 0.0
    smoking_status[(smq020 == 1) & (smq040 == 3)] = 1.0
    smoking_status[(smq020 == 1) & smq040.isin([1, 2])] = 2.0
    out["smoking_status"] = smoking_status
    out["ever_smoker"] = np.where(smoking_status.isna(), np.nan, (smoking_status >= 1).astype(float))
    out["current_smoker"] = np.where(smoking_status.isna(), np.nan, (smoking_status == 2).astype(float))

    # Pack-years (skip-pattern aware)
    pack_years = pd.Series(np.nan, index=ad_sp.index, dtype=float)
    pack_years[smoking_status == 0] = 0.0

    # Clean age started (SMD030: 777/999 missing; 0=never smoked regularly -> 0 pack-years)
    age_start = ad_sp["SMD030"].where((ad_sp["SMD030"] >= 6) & (ad_sp["SMD030"] <= 79))
    pack_years[(smoking_status >= 1) & (ad_sp["SMD030"] == 0)] = 0.0

    # Current smokers
    curr_mask = (smoking_status == 2) & age_start.notna()
    cigs_curr = ad_sp["SMD650"].where((ad_sp["SMD650"] >= 1) & (ad_sp["SMD650"] <= 100))
    days_curr = ad_sp["SMD641"].where((ad_sp["SMD641"] >= 0) & (ad_sp["SMD641"] <= 30), 30.0)
    # Daily smokers (SMQ040==1): 30 days/mo; some days (SMQ040==2): scale by days/30
    avg_cigs_curr = np.where(smq040 == 1, cigs_curr, cigs_curr * (days_curr / 30.0))
    dur_curr = np.maximum(0.0, out["age"] - age_start)
    py_curr = (avg_cigs_curr / 20.0) * dur_curr
    pack_years = np.where(curr_mask & np.isfinite(py_curr), py_curr, pack_years)

    # Former smokers: SMD055 (age last smoked) or SMQ050Q/U (time since quit), SMD057 (cigs/day when quit)
    age_quit = ad_sp["SMD055"].where((ad_sp["SMD055"] >= 6) & (ad_sp["SMD055"] <= 79))
    # Fallback via SMQ050Q/U if SMD055 is NaN
    q_val = ad_sp["SMQ050Q"].where((ad_sp["SMQ050Q"] >= 0) & (ad_sp["SMQ050Q"] < 7000))
    q_unit = ad_sp["SMQ050U"]
    yrs_since = np.where(q_unit == 1, q_val / 365.25,
                np.where(q_unit == 2, q_val / 52.0,
                np.where(q_unit == 3, q_val / 12.0,
                np.where(q_unit == 4, q_val, np.nan))))
    age_quit_est = age_quit.fillna(out["age"] - pd.Series(yrs_since, index=ad_sp.index))
    cigs_form = ad_sp["SMD057"].where((ad_sp["SMD057"] >= 1) & (ad_sp["SMD057"] <= 100))
    dur_form = np.maximum(0.0, age_quit_est - age_start)
    py_form = (cigs_form / 20.0) * dur_form
    form_mask = (smoking_status == 1) & age_start.notna() & age_quit_est.notna() & cigs_form.notna()
    pack_years = np.where(form_mask & np.isfinite(py_form), py_form, pack_years)
    pack_years = pd.Series(pack_years, index=ad_sp.index).where(lambda x: x <= 200.0)
    out["pack_years"] = pack_years

    # Respiratory symptoms (RDQ + CDQ)
    out["cough"] = map_yes_no(ad_sp["RDQ031"])
    out["phlegm"] = map_yes_no(ad_sp["RDQ050"])
    out["wheeze"] = map_yes_no(ad_sp["RDQ070"])
    out["dyspnoea"] = map_yes_no(ad_sp["CDQ010"])

    # Prior diagnoses (MCQ160G emphysema, MCQ160K chronic bronchitis)
    emph = map_yes_no(ad_sp["MCQ160G"])
    bronch = map_yes_no(ad_sp["MCQ160K"])
    prior_diag = pd.Series(np.nan, index=ad_sp.index, dtype=float)
    either_known = emph.notna() | bronch.notna()
    prior_diag[either_known] = ((emph == 1) | (bronch == 1)).astype(float)[either_known]
    out["emphysema_dx"] = emph
    out["bronchitis_dx"] = bronch
    out["prior_bronch_emph"] = prior_diag

    # Spirometry values (mL -> L) & post-BD availability
    out["pre_fvc_L"] = ad_sp["SPXNFVC"].astype(float) / 1000.0
    out["pre_fev1_L"] = ad_sp["SPXNFEV1"].astype(float) / 1000.0
    out["pre_ratio"] = out["pre_fev1_L"] / out["pre_fvc_L"]

    has_post = (
        (ad_sp["SPXBSTAT"] == 1)
        & ad_sp["SPXBQFVC"].isin(["A", "B", "C"])
        & ad_sp["SPXBQFV1"].isin(["A", "B", "C"])
        & ad_sp["SPXBFEV1"].notna() & (ad_sp["SPXBFEV1"] > 0)
        & ad_sp["SPXBFVC"].notna() & (ad_sp["SPXBFVC"] > 0)
    )
    out["has_post_bd"] = has_post.astype(int)
    out["post_fvc_L"] = np.where(has_post, ad_sp["SPXBFVC"].astype(float) / 1000.0, np.nan)
    out["post_fev1_L"] = np.where(has_post, ad_sp["SPXBFEV1"].astype(float) / 1000.0, np.nan)
    out["post_ratio"] = out["post_fev1_L"] / out["post_fvc_L"]

    # Primary used PFT (post-BD where available, else pre-BD)
    out["fev1_L"] = np.where(has_post, out["post_fev1_L"], out["pre_fev1_L"])
    out["fvc_L"] = np.where(has_post, out["post_fvc_L"], out["pre_fvc_L"])
    out["fev1_fvc_ratio"] = out["fev1_L"] / out["fvc_L"]
    out["obstruction"] = (out["fev1_fvc_ratio"] < 0.70).astype(int)

    # Post-BD sensitivity label: 1 = post-BD confirmed (<0.70), 0 = normal pre-BD (>=0.70 without abnormal post) or post-BD >= 0.70;
    # NaN = pre-BD <0.70 without acceptable post-BD test (excluded from post-BD-only sensitivity)
    post_only = pd.Series(np.nan, index=out.index, dtype=float)
    post_only[(out["has_post_bd"] == 1) & (out["post_ratio"] < 0.70)] = 1.0
    post_only[(out["has_post_bd"] == 1) & (out["post_ratio"] >= 0.70)] = 0.0
    post_only[(out["has_post_bd"] == 0) & (out["pre_ratio"] >= 0.70)] = 0.0
    out["obstruction_post_only"] = post_only

    # Hankinson (1999) predicted values & % predicted & GOLD 1-4
    pred_fev1, pred_fvc = compute_hankinson_pred(ad_sp)
    out["pred_fev1_L"] = pred_fev1
    out["pred_fvc_L"] = pred_fvc
    out["fev1_pct_pred"] = (out["fev1_L"] / out["pred_fev1_L"]) * 100.0
    out["fvc_pct_pred"] = (out["fvc_L"] / out["pred_fvc_L"]) * 100.0

    gold = pd.Series(0, index=out.index, dtype=int)  # 0 = non-obstructed, 1..4 = GOLD 1..4
    obs_mask = out["obstruction"] == 1
    pct = out["fev1_pct_pred"]
    gold[obs_mask & (pct >= 80.0)] = 1
    gold[obs_mask & (pct >= 50.0) & (pct < 80.0)] = 2
    gold[obs_mask & (pct >= 30.0) & (pct < 50.0)] = 3
    gold[obs_mask & (pct < 30.0)] = 4
    out["gold_grade"] = gold

    # Splits: 80/20 stratified participant-level internal split (stratified by gold_grade so both obstruction and GOLD 1-4 are represented; seed=42)
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(sss.split(out, out["gold_grade"]))
    split_int = np.array(["train"] * N, dtype=object)
    split_int[te_idx] = "test"
    out["split_internal"] = split_int
    out["split_crosscycle"] = np.where(out["cycle"].isin(["E", "F"]), "train_2007_2010", "test_2011_2012")

    # Feature Audit Table + Strict Assertions (Phase 2)
    t1_base_cols = ["age", "female", "bmi", "smoking_status", "current_smoker", "ever_smoker", "pack_years", "cough", "phlegm", "wheeze", "dyspnoea"]
    t2_cols = t1_base_cols + ["fvc_pct_pred", "fev1_L", "fvc_L", "fev1_fvc_ratio", "fev1_pct_pred"]
    t3a_cols = t1_base_cols + ["fvc_pct_pred"]
    t3b_cols = list(t1_base_cols)

    forbidden_all_spiro = {"pre_fvc_L", "pre_fev1_L", "pre_ratio", "post_fvc_L", "post_fev1_L", "post_ratio", "fev1_L", "fvc_L", "fev1_fvc_ratio", "fev1_pct_pred", "fvc_pct_pred", "obstruction", "obstruction_post_only", "gold_grade"}
    forbidden_fev1 = {"pre_fev1_L", "pre_ratio", "post_fev1_L", "post_ratio", "fev1_L", "fev1_fvc_ratio", "fev1_pct_pred", "obstruction", "obstruction_post_only", "gold_grade"}
    assert not (set(t1_base_cols) & forbidden_all_spiro), "Leakage in T1!"
    assert not (set(t3a_cols) & forbidden_fev1), "Leakage in T3a!"
    assert not (set(t3b_cols) & forbidden_all_spiro), "Leakage in T3b!"
    assert "prior_bronch_emph" not in t1_base_cols, "Prior diagnosis excluded from main T1!"

    audit_rows = [
        ("age", "DEMO", "Yes", "Yes", "Yes", "Yes", "Years (40-79)"),
        ("female", "DEMO", "Yes", "Yes", "Yes", "Yes", "Binary sex indicator (RIAGENDR==2)"),
        ("bmi", "BMX", "Yes", "Yes", "Yes", "Yes", "Body mass index (kg/m^2)"),
        ("smoking_status / current_smoker / ever_smoker", "SMQ", "Yes", "Yes", "Yes", "Yes", "Derived with skip-pattern rules"),
        ("pack_years", "SMQ", "Yes", "Yes", "Yes", "Yes", "Cigarettes/day / 20 * smoking years"),
        ("cough, phlegm, wheeze, dyspnoea", "RDQ/CDQ", "Yes", "Yes", "Yes", "Yes", "Respiratory symptom indicators"),
        ("prior_bronch_emph", "MCQ", "No (Ablation)", "No", "No", "No", "Prior clinician bronchitis/emphysema excluded from main tasks"),
        ("fvc_pct_pred", "SPX/Hankinson", "No", "Yes", "Yes", "No", "Post-BD FVC % pred (else pre-BD); T3a vs T3b check"),
        ("fev1_L, fvc_L, fev1_fvc_ratio, fev1_pct_pred", "SPX/Hankinson", "No", "Yes", "No", "No", "Label-defining spirometry (T2 upper-bound sanity check only)"),
    ]
    df_audit = pd.DataFrame(audit_rows, columns=["feature", "source", "T1_screening", "T2_full_pft", "T3a_reduced_with_FVC", "T3b_clinical_only", "notes"])
    df_audit.to_csv(os.path.join(RES_DIR, "feature_audit.csv"), index=False)

    # Save analytic.parquet
    out.to_parquet(os.path.join(DATA_DIR, "analytic.parquet"), index=False)

    # Missingness rates across analytic cohort N=7966
    miss_cols = ["age", "female", "bmi", "smoking_status", "current_smoker", "pack_years", "cough", "phlegm", "wheeze", "dyspnoea", "prior_bronch_emph", "fvc_pct_pred", "fev1_pct_pred"]
    missingness = {c: {"n_missing": int(out[c].isna().sum()), "pct_missing": round(float(out[c].isna().mean() * 100.0), 2)} for c in miss_cols}

    # Cohort summary JSON (Table II + VI.A)
    def grp_stats(sub):
        return {
            "n": int(len(sub)),
            "pct_of_total": round(float(len(sub) / N * 100.0), 1),
            "age_mean": round(float(sub["age"].mean()), 1),
            "age_sd": round(float(sub["age"].std(ddof=1)), 1),
            "female_n": int(sub["female"].sum()),
            "female_pct": round(float(sub["female"].mean() * 100.0), 1),
            "current_smoker_pct": round(float(sub["current_smoker"].dropna().mean() * 100.0), 1),
            "bmi_mean": round(float(sub["bmi"].dropna().mean()), 1),
            "bmi_sd": round(float(sub["bmi"].dropna().std(ddof=1)), 1),
        }

    gold_counts = {int(g): int((out["gold_grade"] == g).sum()) for g in [1, 2, 3, 4]}
    cohort = {
        "n_adults_40_79": n_adults_40_79,
        "n_acceptable_spirometry": n_acceptable_spiro,
        "n_excluded_missing_height": n_acceptable_spiro - N,
        "N": N,
        "obstructed_n": int(out["obstruction"].sum()),
        "obstructed_pct": round(float(out["obstruction"].mean() * 100.0), 1),
        "no_obstr_n": int((out["obstruction"] == 0).sum()),
        "no_obstr_pct": round(float((out["obstruction"] == 0).mean() * 100.0), 1),
        "post_bd_tested_n": int(out["has_post_bd"].sum()),
        "post_bd_only_n": int(out["obstruction_post_only"].notna().sum()),
        "post_bd_only_obstr_n": int((out["obstruction_post_only"] == 1).sum()),
        "post_bd_only_obstr_pct": round(float((out["obstruction_post_only"] == 1).sum() / out["obstruction_post_only"].notna().sum() * 100.0), 1),
        "gold_counts": gold_counts,
        "overall": grp_stats(out),
        "no_obstr": grp_stats(out[out["obstruction"] == 0]),
        "obstr": grp_stats(out[out["obstruction"] == 1]),
        "split_internal_counts": out["split_internal"].value_counts().to_dict(),
        "split_crosscycle_counts": out["split_crosscycle"].value_counts().to_dict(),
        "missingness": missingness,
    }
    with open(os.path.join(RES_DIR, "cohort.json"), "w", encoding="utf-8") as cf:
        json.dump(cohort, cf, indent=2)

    print(f"[+] Cohort built: N={N} | Obstructed={cohort['obstructed_n']} ({cohort['obstructed_pct']}%) | GOLD 1-4={gold_counts}")
    print("[+] Internal split:", cohort["split_internal_counts"], "| Cross-cycle:", cohort["split_crosscycle_counts"])
    print("[+] Missingness (%):", {k: v["pct_missing"] for k, v in missingness.items()})


if __name__ == "__main__":
    main()
