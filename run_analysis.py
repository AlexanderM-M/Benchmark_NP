#!/usr/bin/env python3
"""Run the complete nanopore benchmarking analysis.

Place ``input_excel.xlsx`` beside this file and run:

    python run_analysis.py

All tabular outputs are written to ``results/`` and all publication figures
are written to ``figures/``.
"""

from __future__ import annotations

import contextlib
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-benchmark-np")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "input_excel.xlsx"
NOTEBOOK = ROOT / "Benchmark_analysis_clean.ipynb"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
FIGURE_CODE_DIR = ROOT / "Figures"

EXPECTED_SHEETS = ("raw_fast", "raw_hac", "raw_sup")
REQUIRED_COLUMNS = {
    "Metadata_SampleID",
    "Metadata_Tissue type",
    "Metadata_Reads generated",
    "Metadata_Estimated Bases",
    "Metadata_Estimated N50",
    "Metadata_CpG Sites",
    "Metadata_Sequencing Coverage \nafter QC",
    "Metadata_Input Amount DNA ng",
    "Metadata_Age at Surgery/\nCSF puncture",
    "Metadata_Sex",
    "Metadata_A260/A280 \nbefore Library",
    "Metadata_A260/230 \nbefore Library",
    "Metadata_Nanodrop before library (ng/µL)",
    "Metadata_Tumor fraction (%)",
    "Metadata_Ploidy",
    "nanoDx_Confidence Score Level",
    "nanoDx_Runtime nanodx",
    "nanoDx_Methylation Class Level",
    "Sturgeon_Sturgeon Confidence Score Level",
    "Sturgeon_Runtime Sturgeon",
    "Sturgeon_Sturgeon Methylation Class Level",
    "MethyLYZR_MethyLYZR Confidence Score Level",
    "MethyLYZR_Runtime Methylyzr",
    "MethyLYZR_MethylYZR Methylation Class Level",
    "MethyLYZR_Histological Diagnosis",
}
POD5_RUNTIME_COLUMNS = {
    "nanoDx_Runtime nanodx (Pod5)",
    "nanoDx_Runtime nanoDx (Pod5)",
}


def flatten_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the workbook's two header rows flattened."""
    frame = frame.copy()
    frame.columns = [
        "_".join(
            str(part).strip()
            for part in column
            if pd.notna(part) and "Unnamed" not in str(part)
        ).strip("_")
        if isinstance(column, tuple)
        else str(column).strip()
        for column in frame.columns
    ]
    return frame


def validate_input() -> None:
    """Fail early with actionable workbook schema errors."""
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Missing {INPUT_FILE.name}. Place it in {ROOT} and rerun "
            "`python run_analysis.py`."
        )

    with pd.ExcelFile(INPUT_FILE) as workbook:
        missing_sheets = sorted(set(EXPECTED_SHEETS) - set(workbook.sheet_names))
        if missing_sheets:
            raise ValueError(
                "Input workbook is missing sheets: " + ", ".join(missing_sheets)
            )

        errors = []
        sample_sets = {}
        for sheet in EXPECTED_SHEETS:
            frame = flatten_columns(
                pd.read_excel(workbook, sheet_name=sheet, header=[0, 1])
            )
            columns = set(frame.columns)
            missing = sorted(REQUIRED_COLUMNS - columns)
            if missing:
                errors.append(f"{sheet}: {', '.join(repr(item) for item in missing)}")
            if not columns.intersection(POD5_RUNTIME_COLUMNS):
                errors.append(
                    f"{sheet}: one nanoDx Pod5 runtime column is required "
                    f"({', '.join(sorted(POD5_RUNTIME_COLUMNS))})"
                )
            if "Metadata_SampleID" in frame:
                sample_ids = frame["Metadata_SampleID"].astype(str).str.strip()
                if sample_ids.empty:
                    errors.append(f"{sheet}: contains no data rows")
                if sample_ids.duplicated().any():
                    errors.append(f"{sheet}: contains duplicate sample identifiers")
                sample_sets[sheet] = set(sample_ids)
        if len(sample_sets) == len(EXPECTED_SHEETS):
            reference = sample_sets[EXPECTED_SHEETS[0]]
            for sheet in EXPECTED_SHEETS[1:]:
                if sample_sets[sheet] != reference:
                    errors.append(
                        f"{sheet}: sample identifiers do not match "
                        f"{EXPECTED_SHEETS[0]}"
                    )
        if errors:
            raise ValueError(
                "Input workbook schema validation failed:\n  - "
                + "\n  - ".join(errors)
                + "\nSee DATA_DICTIONARY.md."
            )


def execute_notebook() -> dict[str, object]:
    """Execute code cells in one Python namespace without saving cell outputs."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace: dict[str, object] = {
        "__name__": "__benchmark_notebook__",
        "__file__": str(NOTEBOOK),
    }
    captured = io.StringIO()
    previous_directory = Path.cwd()
    try:
        os.chdir(ROOT)
        with contextlib.redirect_stdout(captured):
            for index, cell in enumerate(notebook["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                source = "".join(cell.get("source", []))
                try:
                    exec(
                        compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec"),
                        namespace,
                    )
                except Exception as error:
                    raise RuntimeError(
                        f"Notebook execution failed in code cell {index}: {error}"
                    ) from error
    finally:
        os.chdir(previous_directory)
        plt.close("all")
    return namespace


def classifier_complementarity(data: pd.DataFrame, score_columns: dict) -> pd.DataFrame:
    rows = []
    class_columns = [f"class_{name}" for name in score_columns]
    for basecall in ("fast", "hac", "sup"):
        subset = data[data["basecall"] == basecall]
        positive_count = subset[class_columns].sum(axis=1)
        row = {
            "basecall": basecall,
            "n_samples": len(subset),
            "any_classifier_n": int((positive_count >= 1).sum()),
            "any_classifier_pct": 100 * (positive_count >= 1).mean(),
            "exactly_1_n": int((positive_count == 1).sum()),
            "exactly_2_n": int((positive_count == 2).sum()),
            "all_3_n": int((positive_count == 3).sum()),
            "none_n": int((positive_count == 0).sum()),
        }
        for name in score_columns:
            row[f"{name}_only_n"] = int(
                (subset[f"class_{name}"] & (positive_count == 1)).sum()
            )
            row[f"{name}_n"] = int(subset[f"class_{name}"].sum())
            row[f"{name}_pct"] = 100 * subset[f"class_{name}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def tissue_classifier_summary(data: pd.DataFrame, score_columns: dict) -> pd.DataFrame:
    rows = []
    class_columns = [f"class_{name}" for name in score_columns]
    for (basecall, tissue), subset in data.groupby(["basecall", "tissue_group"]):
        row = {
            "basecall": basecall,
            "tissue_group": tissue,
            "n_samples": len(subset),
            "any_classifier_n": int(subset[class_columns].any(axis=1).sum()),
            "any_classifier_pct": 100 * subset[class_columns].any(axis=1).mean(),
        }
        for name in score_columns:
            row[f"{name}_n"] = int(subset[f"class_{name}"].sum())
            row[f"{name}_pct"] = 100 * subset[f"class_{name}"].mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["basecall", "tissue_group"])


def basecaller_stability(
    data: pd.DataFrame, score_columns: dict, thresholds: dict
) -> pd.DataFrame:
    rows = []
    for name, score_column in score_columns.items():
        pivot = data.pivot_table(
            index="Metadata_SampleID",
            columns="basecall",
            values=score_column,
            aggfunc="first",
        ).reindex(columns=["fast", "hac", "sup"])
        status = pivot >= thresholds[name]
        rows.append(
            {
                "classifier": name,
                "n_with_any_score": len(pivot),
                "stable_all_3_n": int((status.nunique(axis=1) == 1).sum()),
                "switcher_n": int((status.nunique(axis=1) > 1).sum()),
                "classified_in_0_n": int((status.fillna(False).sum(axis=1) == 0).sum()),
                "classified_in_1_n": int((status.fillna(False).sum(axis=1) == 1).sum()),
                "classified_in_2_n": int((status.fillna(False).sum(axis=1) == 2).sum()),
                "classified_in_3_n": int((status.fillna(False).sum(axis=1) == 3).sum()),
                "spearman_fast_hac": pivot[["fast", "hac"]]
                .dropna()
                .corr(method="spearman")
                .iloc[0, 1],
                "spearman_fast_sup": pivot[["fast", "sup"]]
                .dropna()
                .corr(method="spearman")
                .iloc[0, 1],
                "spearman_hac_sup": pivot[["hac", "sup"]]
                .dropna()
                .corr(method="spearman")
                .iloc[0, 1],
            }
        )
    return pd.DataFrame(rows)


def any_classifier_transitions(data: pd.DataFrame, score_columns: dict) -> pd.DataFrame:
    sample_tissue = (
        data[data["basecall"] == "fast"][["Metadata_SampleID", "tissue_group"]]
        .drop_duplicates()
        .set_index("Metadata_SampleID")
    )
    status = {}
    for basecall in ("fast", "hac", "sup"):
        subset = data[data["basecall"] == basecall].set_index("Metadata_SampleID")
        status[basecall] = subset[
            [f"class_{name}" for name in score_columns]
        ].any(axis=1)
    table = pd.DataFrame(status).join(sample_tissue)
    rows = []
    for left, right in (("fast", "hac"), ("fast", "sup"), ("hac", "sup")):
        upgraded = ~table[left] & table[right]
        downgraded = table[left] & ~table[right]
        rows.append(
            {
                "pair": f"{left}_to_{right}",
                "upgraded_n": int(upgraded.sum()),
                "downgraded_n": int(downgraded.sum()),
                "stable_classified_n": int((table[left] & table[right]).sum()),
                "stable_unclassified_n": int((~table[left] & ~table[right]).sum()),
                "upgraded_csf_n": int(
                    table.loc[upgraded, "tissue_group"].eq("CSF").sum()
                ),
                "upgraded_fresh_tissue_n": int(
                    table.loc[upgraded, "tissue_group"].eq("Fresh tissue").sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def switch_sample_details(
    data: pd.DataFrame, score_columns: dict, thresholds: dict
) -> pd.DataFrame:
    metadata = (
        data[data["basecall"] == "fast"][
            ["Metadata_SampleID", "Metadata_Tissue type", "Metadata_Input Amount DNA ng"]
        ]
        .drop_duplicates()
        .set_index("Metadata_SampleID")
    )
    rows = []
    for name, score_column in score_columns.items():
        pivot = data.pivot_table(
            index="Metadata_SampleID",
            columns="basecall",
            values=score_column,
            aggfunc="first",
        ).reindex(columns=["fast", "hac", "sup"])
        for left, right in (("fast", "hac"), ("fast", "sup"), ("hac", "sup")):
            left_class = pivot[left] >= thresholds[name]
            right_class = pivot[right] >= thresholds[name]
            changed = left_class.fillna(False) != right_class.fillna(False)
            for sample_id in pivot.index[changed]:
                rows.append(
                    {
                        "sample_id": sample_id,
                        "classifier": name,
                        "pair": f"{left}_to_{right}",
                        "direction": (
                            "upgrade"
                            if not bool(left_class.loc[sample_id])
                            and bool(right_class.loc[sample_id])
                            else "downgrade"
                        ),
                        "left_score": pivot.loc[sample_id, left],
                        "right_score": pivot.loc[sample_id, right],
                        "delta_score": pivot.loc[sample_id, right]
                        - pivot.loc[sample_id, left],
                        "tissue_type": metadata.loc[
                            sample_id, "Metadata_Tissue type"
                        ],
                        "dna_input_ng": metadata.loc[
                            sample_id, "Metadata_Input Amount DNA ng"
                        ],
                    }
                )
    return pd.DataFrame(rows).sort_values(["classifier", "pair", "sample_id"])


def save_results(namespace: dict[str, object]) -> None:
    """Save notebook results and figure prerequisites in stable locations."""
    data = namespace["results_df"]
    score_columns = namespace["SCORE_COLS"]
    thresholds = namespace["THRESHOLDS"]

    tables = {
        "classifier_complementarity.csv": classifier_complementarity(
            data, score_columns
        ),
        "tissue_classifier_summary.csv": tissue_classifier_summary(
            data, score_columns
        ),
        "basecaller_stability.csv": basecaller_stability(
            data, score_columns, thresholds
        ),
        "any_classifier_transition_summary.csv": any_classifier_transitions(
            data, score_columns
        ),
        "switch_sample_details.csv": switch_sample_details(
            data, score_columns, thresholds
        ),
        "classifier_rates.csv": namespace["classifier_rates"].reset_index(),
        "classifier_transition_summary.csv": namespace["transition_summary"],
        "score_shift_summary.csv": namespace["score_shift_summary"],
        "classifier_pattern_summary.csv": namespace["pattern_summary"],
        "label_concordance.csv": namespace["label_concordance_summary"],
        "operating_thresholds.csv": namespace["operating_thresholds"],
        "operating_frontier.csv": namespace["operating_frontier"],
        "single_classifier_contributions.csv": namespace["single_unique_summary"],
        "workflow_yield.csv": namespace["workflow_yield_summary"],
        "leave_one_out_summary.csv": namespace["leave_one_out_summary"],
        "incremental_runtime_yield.csv": namespace["incremental_runtime_yield"],
        "borderline_summary.csv": namespace["borderline_summary"],
        "borderline_enrichment_tests.csv": namespace[
            "borderline_enrichment_tests"
        ],
        "technical_qc_summary.csv": namespace["qc_summary"].reset_index(),
    }
    for filename, table in tables.items():
        table.to_csv(RESULTS_DIR / filename, index=False)

    model = namespace["operating_model"]
    (RESULTS_DIR / "operating_model.txt").write_text(
        model.summary().as_text() + "\n", encoding="utf-8"
    )
    manifest = {
        "input_file": INPUT_FILE.name,
        "input_sha256": hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest(),
        "sheets": list(EXPECTED_SHEETS),
        "python": sys.version.split()[0],
        "packages": {
            package: version(package)
            for package in [
                "matplotlib",
                "numpy",
                "openpyxl",
                "pandas",
                "scipy",
                "statsmodels",
            ]
        },
    }
    (RESULTS_DIR / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def generate_figures() -> None:
    sys.path.insert(0, str(FIGURE_CODE_DIR))
    import generate_categorical_sample_heatmap
    import generate_figures as publication_figures

    publication_figures.main()
    generate_categorical_sample_heatmap.main()
    plt.close("all")


def recompute_quality_controlled_results() -> None:
    sys.path.insert(0, str(FIGURE_CODE_DIR))
    import recompute_results

    recompute_results.main()


def main() -> int:
    print(f"Validating {INPUT_FILE.name} ...")
    validate_input()
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    print("Running notebook analysis ...")
    namespace = execute_notebook()
    print("Saving result tables ...")
    save_results(namespace)
    print("Recomputing quality-controlled statistics ...")
    recompute_quality_controlled_results()
    print("Generating publication figures ...")
    generate_figures()
    print(f"Complete. Results: {RESULTS_DIR}")
    print(f"Complete. Figures: {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
