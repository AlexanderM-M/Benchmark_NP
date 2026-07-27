from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "input_excel.xlsx"

BASECALLS = ["fast", "hac", "sup"]
BASECALL_LABELS = {"fast": "FAST", "hac": "HAC", "sup": "SUP"}
CLASSIFIERS = ["nanoDx", "Sturgeon", "MethyLYZR"]
THRESHOLDS = {"nanoDx": 0.2, "Sturgeon": 0.8, "MethyLYZR": 0.6}

SCORE_COLS = {
    "nanoDx": "nanoDx_Confidence Score Level",
    "Sturgeon": "Sturgeon_Sturgeon Confidence Score Level",
    "MethyLYZR": "MethyLYZR_MethyLYZR Confidence Score Level",
}
RUNTIME_COLS = {
    "nanoDx": "nanoDx_Runtime nanodx",
    "Sturgeon": "Sturgeon_Runtime Sturgeon",
    "MethyLYZR": "MethyLYZR_Runtime Methylyzr",
}

READS_COL = "Metadata_Reads generated"
BASES_COL = "Metadata_Estimated Bases"
N50_COL = "Metadata_Estimated N50"
CPG_COL = "Metadata_CpG Sites"
COVERAGE_COL = "Metadata_Sequencing Coverage \nafter QC"
DNA_COL = "Metadata_Input Amount DNA ng"

# These bounds match the pre-existing simulation notebook's internal-consistency
# checks. They remove obvious unit/entry failures without imposing a study-specific
# read-count or N50 ceiling.
MIN_MEAN_READ_LENGTH = 100.0
MAX_MEAN_READ_LENGTH = 50_000.0
MIN_MEAN_TO_N50_RATIO = 0.05
MAX_MEAN_TO_N50_RATIO = 2.0


def flatten_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [
        "_".join(
            str(part).strip()
            for part in col
            if pd.notna(part) and "Unnamed" not in str(part)
        ).strip("_")
        if isinstance(col, tuple)
        else str(col).strip()
        for col in df.columns
    ]
    return df


def clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace(
            {
                "n.a": None,
                "n.a.": None,
                "N/A": None,
                "nan": None,
                "": None,
            }
        ),
        errors="coerce",
    )


def tissue_group(value: object) -> str:
    text = str(value).strip().lower()
    if "csf" in text or "liq" in text:
        return "CSF"
    if "fresh" in text:
        return "Fresh tissue"
    return "Other"


def add_technical_qc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    positive = (
        df[[READS_COL, BASES_COL, N50_COL]].notna().all(axis=1)
        & (df[READS_COL] > 0)
        & (df[BASES_COL] > 0)
        & (df[N50_COL] > 0)
    )
    df["mean_read_length"] = df[BASES_COL] / df[READS_COL]
    df["mean_to_n50_ratio"] = df["mean_read_length"] / df[N50_COL]
    df["technical_qc_assessable"] = positive
    df["technical_qc_valid"] = (
        df["technical_qc_assessable"]
        & df["mean_read_length"].between(
            MIN_MEAN_READ_LENGTH, MAX_MEAN_READ_LENGTH, inclusive="both"
        )
        & df["mean_to_n50_ratio"].between(
            MIN_MEAN_TO_N50_RATIO, MAX_MEAN_TO_N50_RATIO, inclusive="both"
        )
    )
    df["technical_qc_failed"] = (
        df["technical_qc_assessable"] & ~df["technical_qc_valid"]
    )
    df["cpg_per_gigabase"] = np.where(
        df["technical_qc_valid"] & (df[BASES_COL] > 0),
        df[CPG_COL] / df[BASES_COL] * 1_000_000_000,
        np.nan,
    )
    return df


def load_raw() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    with pd.ExcelFile(WORKBOOK) as workbook:
        for basecall in BASECALLS:
            df = pd.read_excel(
                workbook,
                sheet_name=f"raw_{basecall}",
                header=[0, 1],
            )
            df = flatten_cols(df)
            df["basecall"] = basecall
            frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    df["Metadata_SampleID"] = (
        df["Metadata_SampleID"].astype(str).str.strip()
    )

    numeric_cols = [
        READS_COL,
        BASES_COL,
        N50_COL,
        CPG_COL,
        COVERAGE_COL,
        DNA_COL,
        "Metadata_Tumor fraction (%)",
        "Metadata_Ploidy",
        *SCORE_COLS.values(),
        *RUNTIME_COLS.values(),
        "nanoDx_Runtime nanodx (Pod5)",
        "nanoDx_Runtime nanoDx (Pod5)",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = clean_numeric(df[col])

    df["tissue_group"] = df["Metadata_Tissue type"].map(tissue_group)
    for classifier, score_col in SCORE_COLS.items():
        df[f"class_{classifier}"] = (
            df[score_col] >= THRESHOLDS[classifier]
        )
    class_cols = [f"class_{classifier}" for classifier in CLASSIFIERS]
    df["any_classified"] = df[class_cols].any(axis=1)
    df["n_classifiers"] = df[class_cols].sum(axis=1)
    return add_technical_qc(df)


def zscore(series: pd.Series) -> pd.Series:
    mean = series.mean()
    std = series.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - mean) / std
