from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", "/tmp/matplotlib-benchmarking-analysis"
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from analysis_core import (  # noqa: E402
    BASECALL_LABELS,
    BASECALLS,
    CLASSIFIERS,
    COVERAGE_COL,
    CPG_COL,
    DNA_COL,
    SCORE_COLS,
    THRESHOLDS,
    load_raw,
)


ROOT = SCRIPT_DIR.parent
OUTPUT_STEM = ROOT / "figures" / "categorical_sample_heatmap"
AGE_COL = "Metadata_Age at Surgery/\nCSF puncture"
SEX_COL = "Metadata_Sex"
TISSUE_COL = "Metadata_Tissue type"
HISTOLOGY_COL = "MethyLYZR_Histological Diagnosis"

STATUS_COLORS = {
    "No result": "#D9D9D9",
    "Below threshold": "#F4A261",
    "Classified": "#2A9D8F",
}
AGE_COLORS = {
    "Pediatric (<18)": "#DEEBF7",
    "18–39": "#9ECAE1",
    "40–59": "#6BAED6",
    "60–69": "#3182BD",
    "≥70": "#08519C",
    "Unknown": "#D9D9D9",
}
SEX_COLORS = {
    "Female": "#C44E8A",
    "Male": "#4C78A8",
    "Unknown": "#D9D9D9",
}
TISSUE_COLORS = {
    "CSF": "#5B8FF9",
    "Fresh biopsy": "#61DDAA",
    "Fresh frozen": "#65789B",
    "Other/unknown": "#D9D9D9",
}
COHORT_COLORS = {
    "CSF": "#5B8FF9",
    "Fresh tissue": "#61DDAA",
    "Unknown": "#D9D9D9",
}
DNA_COLORS = {
    "<10 ng": "#EFEDF5",
    "10–49 ng": "#BCBDDC",
    "50–149 ng": "#9E9AC8",
    "≥150 ng": "#6A51A3",
    "Unknown": "#D9D9D9",
}
CPG_COLORS = {
    "<1k": "#EDF8E9",
    "1k–9.9k": "#BAE4B3",
    "10k–99.9k": "#74C476",
    "≥100k": "#238B45",
    "Unknown": "#D9D9D9",
}
COVERAGE_COLORS = {
    "<0.05×": "#FEEDDE",
    "0.05–0.49×": "#FDBE85",
    "0.5–1.99×": "#FD8D3C",
    "≥2×": "#D94701",
    "Unknown": "#D9D9D9",
}
PURITY_260_280_COLORS = {
    "<1.6": "#FEE5D9",
    "1.6–1.79": "#FCAE91",
    "1.8–2.0": "#74C476",
    ">2.0": "#9E9AC8",
    "Unknown": "#D9D9D9",
}
PURITY_260_230_COLORS = {
    "<1.0": "#FEE5D9",
    "1.0–1.79": "#FCAE91",
    "1.8–2.3": "#74C476",
    ">2.3": "#9E9AC8",
    "Unknown": "#D9D9D9",
}
CONC_COLORS = {
    "<5 ng/µL": "#FEE5D9",
    "5–19.9 ng/µL": "#FCAE91",
    "20–99.9 ng/µL": "#FB6A4A",
    "≥100 ng/µL": "#CB181D",
    "Unknown": "#D9D9D9",
}
READS_COLORS = {
    "<50k": "#EFF3FF",
    "50k–199k": "#BDD7E7",
    "200k–999k": "#6BAED6",
    "≥1M": "#2171B5",
    "Unknown": "#D9D9D9",
}
BASES_COLORS = {
    "<0.1 Gb": "#F2F0F7",
    "0.1–0.49 Gb": "#BCBDDC",
    "0.5–1.99 Gb": "#807DBA",
    "≥2 Gb": "#4A1486",
    "Unknown": "#D9D9D9",
}
N50_COLORS = {
    "<1 kb": "#FFF7BC",
    "1–9.9 kb": "#FEC44F",
    "10–99.9 kb": "#FE9929",
    "≥100 kb": "#D95F0E",
    "Unknown": "#D9D9D9",
}
CPG_DENSITY_COLORS = {
    "<10k/Gb": "#EDF8FB",
    "10k–49k/Gb": "#B2E2E2",
    "50k–99k/Gb": "#66C2A4",
    "≥100k/Gb": "#238B45",
    "Unknown": "#D9D9D9",
}
TUMOR_FRACTION_COLORS = {
    "<1%": "#FEEBE2",
    "1–4.9%": "#FBB4B9",
    "5–19.9%": "#F768A1",
    "≥20%": "#AE017E",
    "Unknown": "#D9D9D9",
}
PLOIDY_COLORS = {
    "<1.8": "#E5F5F9",
    "1.8–2.2": "#99D8C9",
    "2.21–3.0": "#41AE76",
    ">3.0": "#006D2C",
    "Unknown": "#D9D9D9",
}
QC_COLORS = {
    "Valid": "#2A9D8F",
    "Failed": "#E76F51",
    "Not assessable": "#D9D9D9",
}
ANY_CLASSIFIER_COLORS = {
    "No classifier": "#D9D9D9",
    "Any classifier": "#2A9D8F",
}
N_CLASSIFIERS_COLORS = {
    "0": "#D9D9D9",
    "1": "#A6CEE3",
    "2": "#FDBF6F",
    "3": "#1B9E77",
}
SCORE_BAND_COLORS = {
    "No result": "#D9D9D9",
    "Low": "#FDD49E",
    "Near threshold": "#FC8D59",
    "Classified": "#91CF60",
    "High confidence": "#1A9850",
}
RUNTIME_COLORS = {
    "<5 min": "#F7FCF5",
    "5–14.9 min": "#C7E9C0",
    "15–59.9 min": "#74C476",
    "≥60 min": "#238B45",
    "Unknown": "#D9D9D9",
}
HISTOLOGY_COLORS = {
    "Glioma": "#4C78A8",
    "Meningioma": "#F58518",
    "Other CNS tumor": "#54A24B",
    "Metastasis/lymphoma": "#E45756",
    "Control/no tumor": "#B279A2",
    "Unavailable": "#D9D9D9",
    "Other/unmapped": "#9D755D",
}

PURITY_260_280_COL = "Metadata_A260/A280 \nbefore Library"
PURITY_260_230_COL = "Metadata_A260/230 \nbefore Library"
NANODROP_COL = "Metadata_Nanodrop before library (ng/µL)"
READS_COL = "Metadata_Reads generated"
BASES_COL = "Metadata_Estimated Bases"
N50_COL = "Metadata_Estimated N50"
TUMOR_FRACTION_COL = "Metadata_Tumor fraction (%)"
PLOIDY_COL = "Metadata_Ploidy"
RUNTIME_COLS = {
    "nanoDx": "nanoDx_Runtime nanodx",
    "Sturgeon": "Sturgeon_Runtime Sturgeon",
    "MethyLYZR": "MethyLYZR_Runtime Methylyzr",
}


def sample_sort_key(sample_id: object) -> tuple[str, int, str]:
    text = str(sample_id).strip()
    match = re.fullmatch(r"([A-Za-z_-]*?)(\d+)", text)
    if match:
        return match.group(1).lower(), int(match.group(2)), text.lower()
    return text.lower(), sys.maxsize, text.lower()


def age_group(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    age = float(value)
    if age < 18:
        return "Pediatric (<18)"
    if age < 40:
        return "18–39"
    if age < 60:
        return "40–59"
    if age < 70:
        return "60–69"
    return "≥70"


def sex_group(value: object) -> str:
    text = str(value).strip().lower()
    if text in {"f", "female", "w", "weiblich"}:
        return "Female"
    if text in {"m", "male", "männlich", "maennlich"}:
        return "Male"
    return "Unknown"


def tissue_group_detailed(value: object) -> str:
    text = str(value).strip().lower()
    if "csf" in text or "liq" in text:
        return "CSF"
    if "frozen" in text:
        return "Fresh frozen"
    if "fresh" in text or "biopsy" in text:
        return "Fresh biopsy"
    return "Other/unknown"


def dna_group(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    value = float(value)
    if value < 10:
        return "<10 ng"
    if value < 50:
        return "10–49 ng"
    if value < 150:
        return "50–149 ng"
    return "≥150 ng"


def cpg_group(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    value = float(value)
    if value < 1_000:
        return "<1k"
    if value < 10_000:
        return "1k–9.9k"
    if value < 100_000:
        return "10k–99.9k"
    return "≥100k"


def coverage_group(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    value = float(value)
    if value < 0.05:
        return "<0.05×"
    if value < 0.5:
        return "0.05–0.49×"
    if value < 2:
        return "0.5–1.99×"
    return "≥2×"


def numeric_value(value: object) -> float | None:
    converted = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(converted):
        return None
    return float(converted)


def purity_260_280_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    if value < 1.6:
        return "<1.6"
    if value < 1.8:
        return "1.6–1.79"
    if value <= 2.0:
        return "1.8–2.0"
    return ">2.0"


def purity_260_230_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    if value < 1.0:
        return "<1.0"
    if value < 1.8:
        return "1.0–1.79"
    if value <= 2.3:
        return "1.8–2.3"
    return ">2.3"


def concentration_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    if value < 5:
        return "<5 ng/µL"
    if value < 20:
        return "5–19.9 ng/µL"
    if value < 100:
        return "20–99.9 ng/µL"
    return "≥100 ng/µL"


def reads_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    if value < 50_000:
        return "<50k"
    if value < 200_000:
        return "50k–199k"
    if value < 1_000_000:
        return "200k–999k"
    return "≥1M"


def bases_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    value_gb = value / 1_000_000_000
    if value_gb < 0.1:
        return "<0.1 Gb"
    if value_gb < 0.5:
        return "0.1–0.49 Gb"
    if value_gb < 2:
        return "0.5–1.99 Gb"
    return "≥2 Gb"


def n50_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    if value < 1_000:
        return "<1 kb"
    if value < 10_000:
        return "1–9.9 kb"
    if value < 100_000:
        return "10–99.9 kb"
    return "≥100 kb"


def cpg_density_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    if value < 10_000:
        return "<10k/Gb"
    if value < 50_000:
        return "10k–49k/Gb"
    if value < 100_000:
        return "50k–99k/Gb"
    return "≥100k/Gb"


def tumor_fraction_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    if value < 1:
        return "<1%"
    if value < 5:
        return "1–4.9%"
    if value < 20:
        return "5–19.9%"
    return "≥20%"


def ploidy_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    if value < 1.8:
        return "<1.8"
    if value <= 2.2:
        return "1.8–2.2"
    if value <= 3.0:
        return "2.21–3.0"
    return ">3.0"


def qc_group(row: pd.Series) -> str:
    if bool(row["technical_qc_valid"]):
        return "Valid"
    if bool(row["technical_qc_failed"]):
        return "Failed"
    return "Not assessable"


def any_classifier_group(value: object) -> str:
    return "Any classifier" if bool(value) else "No classifier"


def n_classifiers_group(value: object) -> str:
    if pd.isna(value):
        return "0"
    return str(int(value))


def score_band(score: object, threshold: float) -> str:
    value = numeric_value(score)
    if value is None:
        return "No result"
    if value < threshold * 0.5:
        return "Low"
    if value < threshold:
        return "Near threshold"
    high_cutoff = threshold + (1 - threshold) * 0.5
    if value < high_cutoff:
        return "Classified"
    return "High confidence"


def runtime_group(value: object) -> str:
    value = numeric_value(value)
    if value is None:
        return "Unknown"
    if value < 5:
        return "<5 min"
    if value < 15:
        return "5–14.9 min"
    if value < 60:
        return "15–59.9 min"
    return "≥60 min"


def histology_group(value: object, tissue: object) -> str:
    if tissue_group_detailed(tissue) == "CSF":
        return "Unavailable"

    text = str(value).strip().lower()
    if text in {"", "nan", "n.a", "none"} or "no histo" in text:
        return "Unavailable"
    if any(
        token in text
        for token in [
            "gliom",
            "gbm",
            "astrocyt",
            "oligodend",
            "ependym",
            "idh",
        ]
    ):
        return "Glioma"
    if "mening" in text:
        return "Meningioma"
    if any(token in text for token in ["metast", "karzinom", "carcinom"]):
        return "Metastasis/lymphoma"
    if any(token in text for token in ["lymphom", "lymphoma"]):
        return "Metastasis/lymphoma"
    if any(
        token in text
        for token in ["kein tumor", "no tumor", "reakt", "react", "control"]
    ):
        return "Control/no tumor"
    if any(
        token in text
        for token in [
            "medullo",
            "atrt",
            "embryonal",
            "hemangio",
            "schwann",
            "neurinom",
            "pituit",
            "melano",
            "pineal",
        ]
    ):
        return "Other CNS tumor"
    return "Other/unmapped"


def classification_status(score: object, threshold: float) -> str:
    if pd.isna(score):
        return "No result"
    if float(score) >= threshold:
        return "Classified"
    return "Below threshold"


def validate_raw(raw: pd.DataFrame) -> None:
    n_samples = raw["Metadata_SampleID"].nunique()
    expected_rows = len(BASECALLS) * n_samples
    if len(raw) != expected_rows:
        raise ValueError(
            "Expected one row per sample and basecaller; "
            f"found {len(raw)} rows for {n_samples} samples."
        )
    duplicate = raw.duplicated(["Metadata_SampleID", "basecall"])
    if duplicate.any():
        duplicate_ids = raw.loc[duplicate, "Metadata_SampleID"].tolist()
        raise ValueError(f"Duplicate sample/basecaller rows: {duplicate_ids}")


def build_sample_table(raw: pd.DataFrame) -> pd.DataFrame:
    validate_raw(raw)
    sample_ids = sorted(raw["Metadata_SampleID"].unique(), key=sample_sort_key)
    hac = (
        raw.loc[raw["basecall"] == "hac"]
        .set_index("Metadata_SampleID")
        .reindex(sample_ids)
    )

    table = pd.DataFrame(index=sample_ids)
    table.index.name = "SampleID"
    table["Age_years"] = hac[AGE_COL]
    table["Age_group"] = hac[AGE_COL].map(age_group)
    table["Sex"] = hac[SEX_COL].map(sex_group)
    table["Cohort"] = hac["tissue_group"].fillna("Unknown")
    table["Tissue_type_raw"] = hac[TISSUE_COL]
    table["Tissue_type"] = hac[TISSUE_COL].map(tissue_group_detailed)
    table["DNA_input_ng"] = hac[DNA_COL]
    table["DNA_input_group"] = hac[DNA_COL].map(dna_group)
    table["A260_A280"] = hac[PURITY_260_280_COL]
    table["A260_A280_group"] = hac[PURITY_260_280_COL].map(
        purity_260_280_group
    )
    table["A260_A230"] = hac[PURITY_260_230_COL]
    table["A260_A230_group"] = hac[PURITY_260_230_COL].map(
        purity_260_230_group
    )
    table["Nanodrop_ng_uL"] = hac[NANODROP_COL]
    table["Nanodrop_group"] = hac[NANODROP_COL].map(concentration_group)
    table["HAC_CpG_sites"] = hac[CPG_COL]
    table["HAC_CpG_group"] = hac[CPG_COL].map(cpg_group)
    table["HAC_coverage"] = hac[COVERAGE_COL]
    table["HAC_coverage_group"] = hac[COVERAGE_COL].map(coverage_group)
    table["Histology_raw"] = hac[HISTOLOGY_COL]
    table["Histology_group"] = [
        histology_group(histology, tissue)
        for histology, tissue in zip(
            hac[HISTOLOGY_COL],
            hac[TISSUE_COL],
            strict=True,
        )
    ]

    for basecall in BASECALLS:
        subset = (
            raw.loc[raw["basecall"] == basecall]
            .set_index("Metadata_SampleID")
            .reindex(sample_ids)
        )
        label = BASECALL_LABELS[basecall]
        table[f"{label}_reads"] = subset[READS_COL]
        table[f"{label}_reads_group"] = subset[READS_COL].map(reads_group)
        table[f"{label}_bases"] = subset[BASES_COL]
        table[f"{label}_bases_group"] = subset[BASES_COL].map(bases_group)
        table[f"{label}_N50"] = subset[N50_COL]
        table[f"{label}_N50_group"] = subset[N50_COL].map(n50_group)
        table[f"{label}_mean_read_length"] = subset["mean_read_length"]
        table[f"{label}_mean_read_length_group"] = subset[
            "mean_read_length"
        ].map(n50_group)
        table[f"{label}_technical_qc"] = subset.apply(qc_group, axis=1)
        table[f"{label}_CpG_sites"] = subset[CPG_COL]
        table[f"{label}_CpG_group"] = subset[CPG_COL].map(cpg_group)
        table[f"{label}_coverage"] = subset[COVERAGE_COL]
        table[f"{label}_coverage_group"] = subset[COVERAGE_COL].map(
            coverage_group
        )
        table[f"{label}_cpg_per_gigabase"] = subset["cpg_per_gigabase"]
        table[f"{label}_cpg_per_gigabase_group"] = subset[
            "cpg_per_gigabase"
        ].map(cpg_density_group)
        table[f"{label}_tumor_fraction"] = subset[TUMOR_FRACTION_COL]
        table[f"{label}_tumor_fraction_group"] = subset[
            TUMOR_FRACTION_COL
        ].map(tumor_fraction_group)
        table[f"{label}_ploidy"] = subset[PLOIDY_COL]
        table[f"{label}_ploidy_group"] = subset[PLOIDY_COL].map(ploidy_group)
        table[f"{label}_any_classifier"] = subset["any_classified"].map(
            any_classifier_group
        )
        table[f"{label}_n_classifiers"] = subset["n_classifiers"].map(
            n_classifiers_group
        )
        total_runtime = pd.Series(0.0, index=subset.index)
        runtime_observed = pd.Series(False, index=subset.index)
        for classifier in CLASSIFIERS:
            runtime = pd.to_numeric(
                subset[RUNTIME_COLS[classifier]],
                errors="coerce",
            )
            total_runtime = total_runtime.add(runtime.fillna(0), fill_value=0)
            runtime_observed |= runtime.notna()
            table[f"{label}_{classifier}_score_band"] = subset[
                SCORE_COLS[classifier]
            ].map(
                lambda score, threshold=THRESHOLDS[classifier]: score_band(
                    score,
                    threshold,
                )
            )
            table[f"{label}_{classifier}_runtime_group"] = subset[
                RUNTIME_COLS[classifier]
            ].map(runtime_group)
            column = f"{label}_{classifier}"
            table[column] = subset[SCORE_COLS[classifier]].map(
                lambda score, threshold=THRESHOLDS[classifier]: (
                    classification_status(score, threshold)
                )
            )
        total_runtime = total_runtime.where(runtime_observed)
        table[f"{label}_total_runtime_group"] = total_runtime.map(runtime_group)
    return table


def build_heatmap_rows(
    table: pd.DataFrame,
) -> list[tuple[str, pd.Series, dict[str, str]]]:
    rows: list[tuple[str, pd.Series, dict[str, str]]] = [
        ("Age group", table["Age_group"], AGE_COLORS),
        ("Sex", table["Sex"], SEX_COLORS),
        ("Cohort", table["Cohort"], COHORT_COLORS),
        ("DNA input", table["DNA_input_group"], DNA_COLORS),
        ("A260/A280", table["A260_A280_group"], PURITY_260_280_COLORS),
        ("A260/230", table["A260_A230_group"], PURITY_260_230_COLORS),
        ("Histology group", table["Histology_group"], HISTOLOGY_COLORS),
    ]
    for basecall in BASECALLS:
        label = BASECALL_LABELS[basecall]
        rows.extend(
            [
                (
                    "Read QC",
                    table[f"{label}_technical_qc"],
                    QC_COLORS,
                ),
                (
                    "CpG sites",
                    table[f"{label}_CpG_group"],
                    CPG_COLORS,
                ),
                (
                    "Coverage",
                    table[f"{label}_coverage_group"],
                    COVERAGE_COLORS,
                ),
                (
                    "Any classifier",
                    table[f"{label}_any_classifier"],
                    ANY_CLASSIFIER_COLORS,
                ),
                (
                    "Classifiers (n)",
                    table[f"{label}_n_classifiers"],
                    N_CLASSIFIERS_COLORS,
                ),
            ]
        )
    return rows


def color_matrix(
    rows: list[tuple[str, pd.Series, dict[str, str]]],
) -> np.ndarray:
    matrix = np.empty((len(rows), len(rows[0][1]), 4), dtype=float)
    for row_index, (_, values, palette) in enumerate(rows):
        missing_color = palette.get("Unknown", palette.get("No result", "#D9D9D9"))
        matrix[row_index] = [
            to_rgba(palette.get(str(value), missing_color))
            for value in values
        ]
    return matrix


def draw_legend_group(
    ax: plt.Axes,
    x: float,
    y: float,
    title: str,
    palette: dict[str, str],
    width: float = 0.46,
    height: float = 0.145,
) -> None:
    ax.add_patch(
        Rectangle(
            (x, y - height),
            width,
            height,
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="#BDBDBD",
            linewidth=0.45,
        )
    )
    ax.text(
        x + 0.012,
        y - 0.014,
        title,
        transform=ax.transAxes,
        fontsize=6.5,
        fontweight="bold",
        va="top",
    )
    items = list(palette.items())
    ncols = 2 if len(items) > 2 else 1
    nrows = int(np.ceil(len(items) / ncols))
    column_width = (width - 0.035) / ncols
    row_step = min(0.024, (height - 0.050) / max(nrows, 1))
    for index, (label, color) in enumerate(items):
        column = index // nrows
        row = index % nrows
        item_x = x + 0.012 + column * column_width
        item_y = y - 0.046 - row * row_step
        ax.add_patch(
            Rectangle(
                (item_x, item_y - 0.010),
                0.010,
                0.018,
                transform=ax.transAxes,
                facecolor=color,
                edgecolor="#666666",
                linewidth=0.25,
            )
        )
        ax.text(
            item_x + 0.014,
            item_y,
            label,
            transform=ax.transAxes,
            fontsize=5.0,
            va="center",
        )


def legend_group_height(palette: dict[str, str]) -> float:
    ncols = 2 if len(palette) > 2 else 1
    nrows = int(np.ceil(len(palette) / ncols))
    return 0.072 + max(nrows - 1, 0) * 0.024


def draw_section_bracket(
    ax: plt.Axes,
    start: int,
    end: int,
    label: str,
) -> None:
    y0 = start - 0.5
    y1 = end - 0.5
    center = (start + end - 1) / 2
    x = -0.043
    tick = 0.008
    transform = ax.get_yaxis_transform()
    ax.plot(
        [x, x],
        [y0, y1],
        transform=transform,
        color="#222222",
        linewidth=1.1,
        clip_on=False,
    )
    ax.plot(
        [x, x + tick],
        [y0, y0],
        transform=transform,
        color="#222222",
        linewidth=1.1,
        clip_on=False,
    )
    ax.plot(
        [x, x + tick],
        [y1, y1],
        transform=transform,
        color="#222222",
        linewidth=1.1,
        clip_on=False,
    )
    ax.text(
        x - 0.013,
        center,
        label,
        transform=transform,
        rotation=90,
        va="center",
        ha="center",
        fontsize=8,
        fontweight="bold",
        color="#444444",
        clip_on=False,
    )


def plot_heatmap(table: pd.DataFrame) -> None:
    rows = build_heatmap_rows(table)
    colors = color_matrix(rows)
    row_labels = [label for label, _, _ in rows]
    sample_ids = table.index.tolist()

    fig = plt.figure(figsize=(33, 7.4))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[25, 4.0],
        wspace=0.018,
    )
    ax = fig.add_subplot(grid[0, 0])
    legend_ax = fig.add_subplot(grid[0, 1])
    legend_ax.axis("off")

    ax.imshow(colors, interpolation="nearest", aspect="auto")
    ax.set_xticks(np.arange(len(sample_ids)))
    ax.set_xticklabels(
        sample_ids,
        rotation=90,
        fontsize=4.8,
        ha="center",
        va="top",
    )
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.2)
    ax.tick_params(axis="y", pad=3)
    ax.set_xlabel("Sample", labelpad=8)

    ax.set_xticks(np.arange(-0.5, len(sample_ids), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.25)
    ax.tick_params(which="minor", bottom=False, left=False)
    metadata_rows = 7
    basecall_block = (len(rows) - metadata_rows) // len(BASECALLS)
    section_bounds = [metadata_rows - 0.5]
    for index in range(1, len(BASECALLS)):
        section_bounds.append(metadata_rows + index * basecall_block - 0.5)
    for boundary in section_bounds:
        ax.axhline(boundary, color="#222222", linewidth=1.4)

    draw_section_bracket(ax, 0, metadata_rows, "METADATA")
    for index, basecall in enumerate(BASECALLS):
        start = metadata_rows + index * basecall_block
        draw_section_bracket(
            ax,
            start,
            start + basecall_block,
            BASECALL_LABELS[basecall],
        )
    ax.set_title(
        "Categorical overview of all samples",
        fontsize=16,
        fontweight="bold",
        pad=12,
    )

    legend_groups = [
        ("Age group", AGE_COLORS),
        ("Sex", SEX_COLORS),
        ("Cohort", COHORT_COLORS),
        ("DNA input", DNA_COLORS),
        ("A260/A280", PURITY_260_280_COLORS),
        ("A260/230", PURITY_260_230_COLORS),
        ("Histology group", HISTOLOGY_COLORS),
        ("Read QC", QC_COLORS),
        ("CpG sites", CPG_COLORS),
        ("Coverage", COVERAGE_COLORS),
        ("Any classifier", ANY_CLASSIFIER_COLORS),
        ("Classifiers (n)", N_CLASSIFIERS_COLORS),
    ]
    y = 0.985
    row_gap = 0.014
    for index in range(0, len(legend_groups), 2):
        left_title, left_palette = legend_groups[index]
        right_title, right_palette = legend_groups[index + 1]
        row_height = max(
            legend_group_height(left_palette),
            legend_group_height(right_palette),
        )
        draw_legend_group(
            legend_ax,
            0.02,
            y,
            left_title,
            left_palette,
            height=row_height,
        )
        draw_legend_group(
            legend_ax,
            0.51,
            y,
            right_title,
            right_palette,
            height=row_height,
        )
        y -= row_height + row_gap

    threshold_text = "Classification thresholds: " + ", ".join(
        f"{classifier} ≥ {THRESHOLDS[classifier]:g}"
        for classifier in CLASSIFIERS
    )
    legend_ax.text(
        0.0,
        max(y - 0.008, 0.012),
        threshold_text,
        transform=legend_ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.8,
    )

    fig.subplots_adjust(left=0.115, right=0.99, top=0.92, bottom=0.12)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            OUTPUT_STEM.with_suffix(f".{extension}"),
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)


def main() -> None:
    OUTPUT_STEM.parent.mkdir(exist_ok=True)
    raw = load_raw()
    table = build_sample_table(raw)
    table.to_csv(OUTPUT_STEM.with_name(f"{OUTPUT_STEM.name}_data.csv"))
    plot_heatmap(table)

    print(f"Samples: {len(table)}")
    for column in [
        "Age_group",
        "Sex",
        "Cohort",
        "DNA_input_group",
        "HAC_CpG_group",
        "HAC_coverage_group",
        "Histology_group",
    ]:
        counts = ", ".join(
            f"{category}={count}"
            for category, count in table[column].value_counts().items()
        )
        print(f"{column}: {counts}")
    print(f"Source table: {OUTPUT_STEM.name}_data.csv")
    print(f"Figure: {OUTPUT_STEM.name}.png/.pdf/.svg")


if __name__ == "__main__":
    main()
