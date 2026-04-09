"""
mimic_utils.py — MIMIC-III Feature Engineering Utilities
=========================================================
Extracts and engineers features for ICU in-hospital mortality prediction.

MIMIC-III tables required (place CSVs in data/):
    PATIENTS.csv, ADMISSIONS.csv, ICUSTAYS.csv,
    CHARTEVENTS.csv, LABEVENTS.csv, DIAGNOSES_ICD.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Item IDs ──────────────────────────────────────────────────────────────────

VITAL_ITEMS = {
    "heart_rate":      [211, 220045],
    "sbp":             [51, 442, 455, 6701, 220179, 220050],
    "dbp":             [8368, 8440, 8441, 8555, 220180, 220051],
    "temp_c":          [223762, 676],
    "temp_f":          [223761, 678],
    "spo2":            [646, 220277],
    "resp_rate":       [615, 618, 220210, 224690],
    "gcs_total":       [198, 226755],
}

LAB_ITEMS = {
    "creatinine":      [50912],
    "bun":             [51006],
    "wbc":             [51301],
    "hemoglobin":      [51222],
    "sodium":          [50824, 50983],
    "glucose":         [50809, 50931],
    "bicarbonate":     [50882],
    "lactate":         [50813],
    "potassium":       [50822, 50971],
    "bilirubin":       [50885],
}

# Physiologically plausible ranges for outlier removal
VITAL_RANGES = {
    "heart_rate":  (20, 300),
    "sbp":         (50, 300),
    "dbp":         (20, 200),
    "temp_c":      (25, 45),
    "spo2":        (50, 100),
    "resp_rate":   (4, 60),
    "gcs_total":   (3, 15),
}

LAB_RANGES = {
    "creatinine":  (0.1, 30),
    "bun":         (1, 200),
    "wbc":         (0.1, 150),
    "hemoglobin":  (2, 25),
    "sodium":      (100, 180),
    "glucose":     (20, 1500),
    "bicarbonate": (5, 50),
    "lactate":     (0.1, 30),
    "potassium":   (1, 10),
    "bilirubin":   (0.1, 50),
}


# ── Data Loaders ──────────────────────────────────────────────────────────────
def load_mimic_tables(data_dir: str) -> dict:                                                                                                                                                                       
    """Load all required MIMIC-III tables from CSV files."""                                                                                                                                                        
    data_dir = Path(data_dir)                                                                                                                                                                                       
    print(f"  DATADIR: {data_dir}")
    tables = {}                                                                                                                                                                                                     
                                                        
    # Small tables — load fully                                                                                                                                                                                     
    small_files = {                                       
        "patients":      "PATIENTS.csv.gz",                                                                                                                                                                         
        "admissions":    "ADMISSIONS.csv.gz",                                                                                                                                                                       
        "icustays":      "ICUSTAYS.csv.gz",
        "diagnoses_icd": "DIAGNOSES_ICD.csv.gz",                                                                                                                                                                    
    }                                                                                                                                                                                                               
    for key, fname in small_files.items():
        path = data_dir / fname                                                                                                                                                                                     
        if not path.exists():                                                                                                                                                                                       
            path = data_dir / fname.lower()
        if path.exists():                                                                                                                                                                                           
            print(f"  Loading {fname}...", end=" ")       
            df = pd.read_csv(path, low_memory=False)                                                                                                                                                                
            df.columns = df.columns.str.lower()
            tables[key] = df                                                                                                                                                                                        
            print(f"{len(df):,} rows")                    
        else:                                                                                                                                                                                                       
            print(f"  WARNING: {fname} not found at {path}")

    # Large tables — chunk-load and filter to relevant item IDs only                                                                                                                                                
    all_vital_ids = [iid for ids in VITAL_ITEMS.values() for iid in ids]
    all_lab_ids   = [iid for ids in LAB_ITEMS.values()   for iid in ids]                                                                                                                                            
                                                                                                                                                                                                                    
    for key, fname, keep_ids in [                                                                                                                                                                                   
        ("chartevents", "CHARTEVENTS.csv.gz", all_vital_ids),                                                                                                                                                       
        ("labevents",   "LABEVENTS.csv.gz",   all_lab_ids),                                                                                                                                                         
    ]:
        path = data_dir / fname                                                                                                                                                                                     
        if not path.exists():                             
            path = data_dir / fname.lower()                                                                                                                                                                         
        if not path.exists():
            print(f"  WARNING: {fname} not found at {path}")                                                                                                                                                        
            continue                                      

        print(f"  Loading {fname} (chunked)...", end=" ")                                                                                                                                                           
        chunks = []
        for chunk in pd.read_csv(path, low_memory=False, chunksize=500_000):                                                                                                                                        
            chunk.columns = chunk.columns.str.lower()                                                                                                                                                               
            chunk = chunk[chunk["itemid"].isin(keep_ids)]
            chunks.append(chunk)                                                                                                                                                                                    
        tables[key] = pd.concat(chunks, ignore_index=True)
        print(f"{len(tables[key]):,} rows (filtered)")                                                                                                                                                              
                                                        
    return tables


# ── Cohort Selection ──────────────────────────────────────────────────────────

def build_cohort(tables: dict) -> pd.DataFrame:
    """
    Inclusion criteria (mirrors standard MIMIC-III mortality studies):
      - First ICU stay per patient
      - Age >= 18 at admission
      - ICU LOS >= 24 hours (enough time to collect features)
    Returns one row per ICU stay with outcome label (hospital_expire_flag).
    """
    patients    = tables["patients"].copy()
    admissions  = tables["admissions"].copy()
    icustays    = tables["icustays"].copy()

    # Parse timestamps
    for col in ["admittime", "dischtime", "deathtime"]:
        if col in admissions.columns:
            admissions[col] = pd.to_datetime(admissions[col])
    for col in ["intime", "outtime"]:
        icustays[col] = pd.to_datetime(icustays[col])
    patients["dob"] = pd.to_datetime(patients["dob"], errors="coerce")
    # Clip extreme DOBs (>89 anonymization shifts birth year to ~1800)
    # Pandas nanosecond timestamps overflow beyond ~1677; clip to 1900
    patients["dob"] = patients["dob"].clip(lower=pd.Timestamp("1900-01-01"))

    # First ICU stay per patient
    icustays_sorted = icustays.sort_values(["subject_id", "intime"])
    first_icu = icustays_sorted.drop_duplicates(subset=["subject_id"], keep="first").copy()

    # Merge
    cohort = first_icu.merge(admissions[["hadm_id", "admittime", "hospital_expire_flag",
                                         "admission_type", "ethnicity"]],
                              on="hadm_id", how="left")
    cohort = cohort.merge(patients[["subject_id", "dob", "gender"]], on="subject_id", how="left")

    # Age at admission — use year difference to avoid int64 overflow from
    # MIMIC-III's >89 anonymization (DOB shifted centuries into the past)
    cohort["age"] = cohort["admittime"].dt.year - cohort["dob"].dt.year
    cohort.loc[cohort["age"] > 150, "age"] = 91.4

    # ICU LOS in hours
    cohort["icu_los_hours"] = (cohort["outtime"] - cohort["intime"]).dt.total_seconds() / 3600

    # Inclusion filters
    cohort = cohort[cohort["age"] >= 18]
    cohort = cohort[cohort["icu_los_hours"] >= 24]
    cohort = cohort.dropna(subset=["hospital_expire_flag"])

    cohort["label"] = cohort["hospital_expire_flag"].astype(int)

    print(f"\nCohort: {len(cohort):,} ICU stays | "
          f"Mortality rate: {cohort['label'].mean():.1%}")
    return cohort.reset_index(drop=True)


# ── Static Features ───────────────────────────────────────────────────────────

def extract_static_features(cohort: pd.DataFrame) -> pd.DataFrame:
    """Demographics and admission-level features."""
    df = cohort[["subject_id", "hadm_id", "icustay_id"]].copy()

    # Age
    df["age"] = cohort["age"]

    # Gender
    df["gender_m"] = (cohort["gender"].str.upper() == "M").astype(int)

    # Admission type
    adm_dummies = pd.get_dummies(cohort["admission_type"].str.upper(),
                                  prefix="adm", drop_first=False)
    df = pd.concat([df, adm_dummies], axis=1)

    # Ethnicity (simplified)
    eth = cohort["ethnicity"].str.upper().fillna("UNKNOWN")
    df["eth_white"]    = eth.str.contains("WHITE").astype(int)
    df["eth_black"]    = eth.str.contains("BLACK").astype(int)
    df["eth_hispanic"] = eth.str.contains("HISPANIC").astype(int)
    df["eth_asian"]    = eth.str.contains("ASIAN").astype(int)
    df["eth_other"]    = (~(df["eth_white"] | df["eth_black"] |
                            df["eth_hispanic"] | df["eth_asian"])).astype(int)

    # ICU care unit
    unit_dummies = pd.get_dummies(cohort["first_careunit"].str.upper(),
                                   prefix="unit", drop_first=False)
    df = pd.concat([df, unit_dummies], axis=1)

    return df


# ── Temporal Feature Extraction ───────────────────────────────────────────────

def _extract_first_n_hours(events_df: pd.DataFrame,
                            cohort: pd.DataFrame,
                            charttime_col: str,
                            hours: int = 24) -> pd.DataFrame:
    """Filter events to first N hours of ICU stay."""
    merged = events_df.merge(
        cohort[["icustay_id", "intime"]], on="icustay_id", how="inner"
    )
    merged["hours_from_admit"] = (
        pd.to_datetime(merged[charttime_col]) - merged["intime"]
    ).dt.total_seconds() / 3600
    return merged[(merged["hours_from_admit"] >= 0) &
                  (merged["hours_from_admit"] <= hours)]


def extract_vital_features(tables: dict, cohort: pd.DataFrame,
                            hours: int = 24) -> pd.DataFrame:
    """
    Extracts first-N-hour vital sign statistics per ICU stay.
    Returns min, max, mean, std for each vital.
    """
    chartevents = tables["chartevents"].copy()
    chartevents["charttime"] = pd.to_datetime(chartevents["charttime"])
    chartevents["valuenum"]  = pd.to_numeric(chartevents["valuenum"], errors="coerce")
    chartevents = chartevents.dropna(subset=["icustay_id", "valuenum"])
    chartevents["icustay_id"] = chartevents["icustay_id"].astype(int)

    all_item_ids = [iid for ids in VITAL_ITEMS.values() for iid in ids]
    chartevents = chartevents[chartevents["itemid"].isin(all_item_ids)]

    # Map itemid → vital name
    itemid_to_vital = {}
    for vital, ids in VITAL_ITEMS.items():
        for iid in ids:
            itemid_to_vital[iid] = vital
    chartevents["vital"] = chartevents["itemid"].map(itemid_to_vital)

    # Normalize temperature to Celsius
    f_mask = chartevents["vital"] == "temp_f"
    chartevents.loc[f_mask, "valuenum"] = \
        (chartevents.loc[f_mask, "valuenum"] - 32) * 5 / 9
    chartevents.loc[f_mask, "vital"] = "temp_c"

    # First N hours
    cohort_icu = cohort[["icustay_id", "intime"]].copy()
    cohort_icu["icustay_id"] = cohort_icu["icustay_id"].astype(int)
    early = _extract_first_n_hours(chartevents, cohort_icu, "charttime", hours)

    # Remove outliers
    for vital, (lo, hi) in VITAL_RANGES.items():
        mask = early["vital"] == vital
        early = early[~(mask & ((early["valuenum"] < lo) | (early["valuenum"] > hi)))]

    # Aggregate
    agg = (early.groupby(["icustay_id", "vital"])["valuenum"]
               .agg(["min", "max", "mean", "std"])
               .reset_index())
    agg.columns = ["icustay_id", "vital", "min", "max", "mean", "std"]

    # Pivot to wide format
    wide = agg.pivot_table(index="icustay_id", columns="vital",
                            values=["min", "max", "mean", "std"])
    wide.columns = [f"vital_{v}_{s}" for s, v in wide.columns]
    wide = wide.reset_index()

    return wide


def extract_lab_features(tables: dict, cohort: pd.DataFrame,
                          hours: int = 24) -> pd.DataFrame:
    """Extracts first-N-hour lab value statistics per ICU stay.
    LABEVENTS has no icustay_id — joins via hadm_id and filters by admittime window.
    """
    labevents = tables["labevents"].copy()
    labevents["charttime"] = pd.to_datetime(labevents["charttime"])
    labevents["valuenum"]  = pd.to_numeric(labevents["valuenum"], errors="coerce")
    labevents = labevents.dropna(subset=["hadm_id", "valuenum"])
    labevents["hadm_id"] = labevents["hadm_id"].astype(int)

    all_item_ids = [iid for ids in LAB_ITEMS.values() for iid in ids]
    labevents = labevents[labevents["itemid"].isin(all_item_ids)]

    itemid_to_lab = {}
    for lab, ids in LAB_ITEMS.items():
        for iid in ids:
            itemid_to_lab[iid] = lab
    labevents["lab"] = labevents["itemid"].map(itemid_to_lab)

    # Join via hadm_id, use ICU intime as the reference window start
    cohort_hadm = cohort[["icustay_id", "hadm_id", "intime"]].copy()
    cohort_hadm["hadm_id"] = cohort_hadm["hadm_id"].astype(int)

    merged = labevents.merge(cohort_hadm, on="hadm_id", how="inner")
    merged["hours_from_admit"] = (
        merged["charttime"] - merged["intime"]
    ).dt.total_seconds() / 3600
    early = merged[(merged["hours_from_admit"] >= 0) &
                   (merged["hours_from_admit"] <= hours)]

    for lab, (lo, hi) in LAB_RANGES.items():
        mask = early["lab"] == lab
        early = early[~(mask & ((early["valuenum"] < lo) | (early["valuenum"] > hi)))]

    agg = (early.groupby(["icustay_id", "lab"])["valuenum"]
               .agg(["min", "max", "mean"])
               .reset_index())
    agg.columns = ["icustay_id", "lab", "min", "max", "mean"]

    wide = agg.pivot_table(index="icustay_id", columns="lab",
                            values=["min", "max", "mean"])
    wide.columns = [f"lab_{l}_{s}" for s, l in wide.columns]
    wide = wide.reset_index()

    return wide


def extract_diagnosis_features(tables: dict, cohort: pd.DataFrame,
                                top_n: int = 50) -> pd.DataFrame:
    """
    Extracts top-N ICD-9 diagnosis codes as binary features (bag of codes).
    """
    diag = tables["diagnoses_icd"].copy()
    cohort_hadm = cohort[["hadm_id"]].drop_duplicates()
    diag = diag.merge(cohort_hadm, on="hadm_id", how="inner")

    # Top-N most frequent codes
    top_codes = (diag["icd9_code"].value_counts()
                     .head(top_n).index.tolist())

    diag_filtered = diag[diag["icd9_code"].isin(top_codes)].copy()
    diag_filtered["value"] = 1

    wide = diag_filtered.pivot_table(
        index="hadm_id", columns="icd9_code", values="value",
        aggfunc="max", fill_value=0
    ).reset_index()
    wide.columns = ["hadm_id"] + [f"diag_{c}" for c in wide.columns[1:]]

    return wide


# ── Temporal Sequence Extraction (for LSTM/Transformer) ──────────────────────

def extract_temporal_sequences(tables: dict, cohort: pd.DataFrame,
                                hours: int = 24,
                                n_bins: int = 12) -> tuple:
    """
    Builds a 3D tensor (N_patients, n_bins, n_vitals) for temporal models.
    Divides the first N hours into equal-width bins and takes the mean per bin.
    Missing values are forward-filled, then filled with the global median.

    Returns:
        sequences:  np.ndarray (N, n_bins, n_vitals)
        icustay_ids: list
        vital_names: list
    """
    chartevents = tables["chartevents"].copy()
    chartevents["charttime"] = pd.to_datetime(chartevents["charttime"])
    chartevents["valuenum"]  = pd.to_numeric(chartevents["valuenum"], errors="coerce")
    chartevents = chartevents.dropna(subset=["icustay_id", "valuenum"])
    chartevents["icustay_id"] = chartevents["icustay_id"].astype(int)

    vital_list = ["heart_rate", "sbp", "dbp", "temp_c", "spo2", "resp_rate", "gcs_total"]
    all_item_ids = [iid for v in vital_list for iid in VITAL_ITEMS[v]]
    chartevents = chartevents[chartevents["itemid"].isin(all_item_ids)]

    itemid_to_vital = {}
    for vital in vital_list:
        for iid in VITAL_ITEMS[vital]:
            itemid_to_vital[iid] = vital
    chartevents["vital"] = chartevents["itemid"].map(itemid_to_vital)

    f_mask = chartevents["vital"] == "temp_f"
    chartevents.loc[f_mask, "valuenum"] = \
        (chartevents.loc[f_mask, "valuenum"] - 32) * 5 / 9
    chartevents.loc[f_mask, "vital"] = "temp_c"

    cohort_icu = cohort[["icustay_id", "intime"]].copy()
    cohort_icu["icustay_id"] = cohort_icu["icustay_id"].astype(int)
    early = _extract_first_n_hours(chartevents, cohort_icu, "charttime", hours)

    # Remove outliers
    for vital, (lo, hi) in VITAL_RANGES.items():
        if vital in vital_list:
            mask = early["vital"] == vital
            early = early[~(mask & ((early["valuenum"] < lo) | (early["valuenum"] > hi)))]

    # Bin into time slots
    bin_size = hours / n_bins
    early["time_bin"] = (early["hours_from_admit"] // bin_size).astype(int).clip(0, n_bins - 1)

    # Mean per (icustay_id, vital, time_bin)
    binned = (early.groupby(["icustay_id", "vital", "time_bin"])["valuenum"]
                   .mean().reset_index())

    # Pivot: rows = (icustay_id, time_bin), cols = vitals
    pivot = binned.pivot_table(index=["icustay_id", "time_bin"],
                                columns="vital", values="valuenum")
    pivot = pivot.reindex(columns=vital_list)  # consistent column order

    # Build 3D array
    valid_ids = cohort_icu["icustay_id"].tolist()
    sequences = []
    final_ids = []

    # Global medians for imputation
    global_medians = pivot.median()

    for icustay_id in valid_ids:
        if icustay_id not in pivot.index.get_level_values(0):
            continue
        ts = pivot.loc[icustay_id].reindex(range(n_bins))
        # Forward fill, then backward fill, then global median
        ts = ts.ffill().bfill()
        ts = ts.fillna(global_medians)
        sequences.append(ts.values)
        final_ids.append(icustay_id)

    sequences = np.array(sequences, dtype=np.float32)

    # Normalize each vital to [0, 1] range
    for i, vital in enumerate(vital_list):
        lo, hi = VITAL_RANGES[vital]
        sequences[:, :, i] = np.clip(sequences[:, :, i], lo, hi)
        sequences[:, :, i] = (sequences[:, :, i] - lo) / (hi - lo)

    print(f"Temporal sequences: {sequences.shape}  "
          f"(patients × time_bins × vitals)")
    return sequences, final_ids, vital_list


# ── Feature Assembly ──────────────────────────────────────────────────────────

def assemble_features(cohort: pd.DataFrame,
                       static_df: pd.DataFrame,
                       vital_df: pd.DataFrame,
                       lab_df: pd.DataFrame,
                       diag_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merges all feature DataFrames into a single wide table.
    Imputes missing values with median (clinical standard for tabular EHR).
    """
    cohort_ids = cohort[["subject_id", "hadm_id", "icustay_id", "label"]].copy()
    cohort_ids["icustay_id"] = cohort_ids["icustay_id"].astype(int)

    df = cohort_ids.merge(static_df.drop(columns=["subject_id", "hadm_id"], errors="ignore"),
                          on="icustay_id", how="left")
    df = df.merge(vital_df, on="icustay_id", how="left")
    df = df.merge(lab_df, on="icustay_id", how="left")
    df = df.merge(diag_df, on="hadm_id", how="left")

    # Median imputation for numeric columns
    feature_cols = [c for c in df.columns
                    if c not in ["subject_id", "hadm_id", "icustay_id", "label"]]
    df[feature_cols] = df[feature_cols].apply(
        lambda col: col.fillna(col.median()) if col.dtype in [np.float64, np.float32, int]
                    else col.fillna(0)
    )

    print(f"\nFeature matrix: {df.shape[0]:,} patients × {len(feature_cols)} features")
    print(f"Missing after imputation: {df[feature_cols].isna().sum().sum()}")
    return df
