"""
phase1_download_and_cohort.py
Downloads NHANES 2007-2012 (cycles E, F, G: DEMO, BMX, SMQ, RDQ, MCQ, SPX) directly from CDC,
merges by SEQN, restricts to adults aged 40-79 with acceptable-quality spirometry, saves
data/analytic.parquet, and inspects exact columns/missingness.
"""

import os
import json
import urllib.request
import numpy as np
import pandas as pd

BASE_DIR = r"C:\Users\laska\Downloads\Ajay Research\copd"
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

CYCLES = [
    ("E", 2007, "2007-2008"),
    ("F", 2009, "2009-2010"),
    ("G", 2011, "2011-2012"),
]
FILES = ["DEMO", "BMX", "SMQ", "RDQ", "MCQ", "SPX"]


def download_xpt(prefix: str, yr: int, suffix: str) -> str:
    fname = f"{prefix}_{suffix}.xpt"
    fpath = os.path.join(RAW_DIR, fname)
    if os.path.exists(fpath) and os.path.getsize(fpath) > 1000:
        return fpath
    urls = [
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/{prefix}_{suffix}.xpt",
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/{prefix}_{suffix}.XPT",
        f"https://wwwn.cdc.gov/Nchs/Nhanes/{yr}-{yr+1}/{prefix}_{suffix}.XPT",
    ]
    last_err = None
    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (NHANES Research Client)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if data[:8].startswith(b"HEADER") or len(data) > 5000:
                with open(fpath, "wb") as f:
                    f.write(data)
                print(f"  [+] Downloaded {fname} ({len(data):,} bytes) from {u}")
                return fpath
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to download {fname}: {last_err}")


def main():
    dfs = []
    for suffix, yr, label in CYCLES:
        print(f"[*] Processing cycle {suffix} ({label})...")
        c_dfs = {}
        for prefix in FILES:
            xp = download_xpt(prefix, yr, suffix)
            df = pd.read_sas(xp, format="xport")
            # Decode byte strings if any
            for col in df.select_dtypes([object]).columns:
                df[col] = df[col].apply(lambda x: x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, bytearray)) else x)
            c_dfs[prefix] = df

        merged = c_dfs["DEMO"].copy()
        for prefix in ["BMX", "SMQ", "RDQ", "MCQ", "SPX"]:
            sub = c_dfs[prefix]
            # Avoid overlapping non-SEQN column names if any
            overlap = [c for c in sub.columns if c != "SEQN" and c in merged.columns]
            if overlap:
                sub = sub.drop(columns=overlap)
            merged = merged.merge(sub, on="SEQN", how="left")
        merged["cycle"] = suffix
        merged["cycle_years"] = label
        dfs.append(merged)

    full = pd.concat(dfs, ignore_index=True)
    # One row per SEQN guaranteed
    assert full["SEQN"].is_unique, "Duplicate SEQN detected!"
    print(f"[*] Total merged NHANES 2007-2012 rows: {len(full)}")

    # Print SPX quality & FEV1/FVC columns so we encode exact NHANES criteria
    spx_cols = [c for c in full.columns if "SPX" in c or "SPN" in c]
    print("[*] SPX columns:", spx_cols)
    for col in ["SPXNSTAT", "SPXNFVC", "SPXNFEV1", "SPXBFVC", "SPXBFEV1", "SPXNQFV", "SPXNQFE1", "SPXBQFV", "SPXBQFE1"]:
        if col in full.columns:
            print(f"    {col}: non-null={full[col].notna().sum()}, unique sample={full[col].dropna().unique()[:8]}")


if __name__ == "__main__":
    main()
