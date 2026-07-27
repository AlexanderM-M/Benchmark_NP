from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from analysis_core import (
    BASECALLS,
    BASES_COL,
    CLASSIFIERS,
    CPG_COL,
    N50_COL,
    RUNTIME_COLS,
    SCORE_COLS,
    THRESHOLDS,
    load_raw,
    zscore,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def scalar(value: object) -> object:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def operating_model(df: pd.DataFrame) -> tuple[object, pd.DataFrame, dict]:
    model_df = df[df[CPG_COL].notna() & (df[CPG_COL] > 0)].copy()
    model_df["success"] = model_df["any_classified"].astype(int)
    model_df["log10_cpg"] = np.log10(model_df[CPG_COL])
    model_df["z_log10_cpg"] = zscore(model_df["log10_cpg"])

    model = smf.glm(
        "success ~ z_log10_cpg + C(basecall) + C(tissue_group)",
        data=model_df,
        family=sm.families.Binomial(),
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": model_df["Metadata_SampleID"]},
    )

    cpg_mean = model_df["log10_cpg"].mean()
    cpg_std = model_df["log10_cpg"].std(ddof=0)
    observed_tissues = (
        model_df["tissue_group"].value_counts(normalize=True).to_dict()
    )
    cpg_grid = np.geomspace(
        model_df[CPG_COL].quantile(0.05),
        model_df[CPG_COL].quantile(0.95),
        500,
    )
    thresholds = []
    for basecall in BASECALLS:
        marginal = np.zeros(len(cpg_grid))
        for tissue, weight in observed_tissues.items():
            grid = pd.DataFrame(
                {
                    "basecall": basecall,
                    "tissue_group": tissue,
                    "z_log10_cpg": (np.log10(cpg_grid) - cpg_mean) / cpg_std,
                }
            )
            marginal += weight * model.predict(grid)
        reached = cpg_grid[marginal >= 0.8]
        thresholds.append(
            {
                "basecall": basecall,
                "cpg_for_80pct_marginal_success": (
                    float(reached[0]) if len(reached) else np.nan
                ),
            }
        )

    summary = {
        "operating_n_observations": int(model.nobs),
        "operating_n_samples": int(model_df["Metadata_SampleID"].nunique()),
        "cpg_or_per_sd": float(np.exp(model.params["z_log10_cpg"])),
        "cpg_p": float(model.pvalues["z_log10_cpg"]),
        "hac_vs_fast_or": float(np.exp(model.params["C(basecall)[T.hac]"])),
        "hac_vs_fast_p": float(model.pvalues["C(basecall)[T.hac]"]),
        "sup_vs_fast_or": float(np.exp(model.params["C(basecall)[T.sup]"])),
        "sup_vs_fast_p": float(model.pvalues["C(basecall)[T.sup]"]),
    }
    return model, pd.DataFrame(thresholds), summary


def runtime_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for basecall in BASECALLS:
        subset = df[df["basecall"] == basecall].copy()
        runtime = subset[list(RUNTIME_COLS.values())]
        complete = runtime.notna().all(axis=1)
        complete_subset = subset.loc[complete]
        total_hours = runtime.loc[complete].sum(axis=1) / 60
        rows.append(
            {
                "basecall": basecall,
                "n_complete_runtime": int(complete.sum()),
                "mean_full_workflow_hours": float(total_hours.mean()),
                "median_full_workflow_hours": float(total_hours.median()),
                "classifiable_n_complete_runtime": int(
                    complete_subset["any_classified"].sum()
                ),
                "classifiable_pct_complete_runtime": float(
                    100 * complete_subset["any_classified"].mean()
                ),
                "classifiable_samples_per_runtime_hour": float(
                    complete_subset["any_classified"].sum()
                    / (len(complete_subset) * total_hours.mean())
                ),
            }
        )
    table = pd.DataFrame(rows)
    summary = {
        f"{row.basecall}_{column}": scalar(getattr(row, column))
        for row in table.itertuples(index=False)
        for column in [
            "n_complete_runtime",
            "mean_full_workflow_hours",
            "median_full_workflow_hours",
            "classifiable_n_complete_runtime",
            "classifiable_pct_complete_runtime",
            "classifiable_samples_per_runtime_hour",
        ]
    }
    return table, summary


def read_length_summary(df: pd.DataFrame) -> dict:
    hac = df[
        (df["basecall"] == "hac")
        & df["technical_qc_valid"]
        & df[N50_COL].notna()
        & df[CPG_COL].notna()
        & (df[N50_COL] > 0)
        & (df[CPG_COL] > 0)
    ]
    rho, pvalue = stats.spearmanr(hac[N50_COL], hac[CPG_COL])
    return {
        "read_length_n": int(len(hac)),
        "read_length_spearman_rho": float(rho),
        "read_length_spearman_p": float(pvalue),
    }


def density_summary(df: pd.DataFrame) -> dict:
    valid = df[
        df["technical_qc_valid"]
        & df["cpg_per_gigabase"].notna()
        & (df["cpg_per_gigabase"] > 0)
    ].copy()
    valid["log10_cpg_per_gigabase"] = np.log10(valid["cpg_per_gigabase"])
    valid["z_log10_cpg_per_gigabase"] = zscore(
        valid["log10_cpg_per_gigabase"]
    )
    valid["log10_bases"] = np.log10(valid[BASES_COL])
    valid["z_log10_bases"] = zscore(valid["log10_bases"])
    valid["success"] = valid["any_classified"].astype(int)
    model = smf.glm(
        "success ~ z_log10_cpg_per_gigabase + z_log10_bases + "
        "C(basecall) + C(tissue_group)",
        data=valid,
        family=sm.families.Binomial(),
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": valid["Metadata_SampleID"]},
    )
    return {
        "density_model_n_observations": int(model.nobs),
        "density_or_per_sd": float(
            np.exp(model.params["z_log10_cpg_per_gigabase"])
        ),
        "density_p": float(model.pvalues["z_log10_cpg_per_gigabase"]),
        "bases_or_per_sd": float(np.exp(model.params["z_log10_bases"])),
        "bases_p": float(model.pvalues["z_log10_bases"]),
    }


def score_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for basecall in BASECALLS:
        subset = df[df["basecall"] == basecall]
        for classifier in CLASSIFIERS:
            score = subset[SCORE_COLS[classifier]]
            threshold = THRESHOLDS[classifier]
            scaled = pd.Series(
                np.where(
                    score >= threshold,
                    (score - threshold) / (1 - threshold),
                    (score - threshold) / threshold,
                ),
                index=score.index,
            ).where(score.notna())
            rows.append(
                {
                    "basecall": basecall,
                    "classifier": classifier,
                    "mean_raw_score": float(score.mean()),
                    "mean_threshold_scaled_score": float(scaled.mean()),
                    "n_score": int(score.notna().sum()),
                }
            )
    table = pd.DataFrame(rows)
    aggregate = table.groupby("basecall")["mean_threshold_scaled_score"].mean()
    summary = {
        f"{basecall}_mean_threshold_scaled_score": float(value)
        for basecall, value in aggregate.items()
    }
    return table, summary


def qc_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("basecall")
        .agg(
            total_n=("technical_qc_valid", "size"),
            assessable_n=("technical_qc_assessable", "sum"),
            valid_n=("technical_qc_valid", "sum"),
            failed_n=("technical_qc_failed", "sum"),
        )
        .assign(unassessable_n=lambda table: table["total_n"] - table["assessable_n"])
        .reset_index()
    )


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    data = load_raw()
    model, thresholds, operating = operating_model(data)
    runtime, runtime_stats = runtime_summary(data)
    scores, score_stats = score_summary(data)
    qc = qc_summary(data)
    statistics = {
        **operating,
        **runtime_stats,
        **read_length_summary(data),
        **density_summary(data),
        **score_stats,
    }

    thresholds.to_csv(RESULTS / "operating_thresholds_qc.csv", index=False)
    runtime.to_csv(RESULTS / "runtime_normalized_yield_qc.csv", index=False)
    scores.to_csv(RESULTS / "threshold_scaled_scores.csv", index=False)
    qc.to_csv(RESULTS / "technical_qc_summary.csv", index=False)
    (RESULTS / "operating_model_qc.txt").write_text(
        model.summary().as_text() + "\n", encoding="utf-8"
    )
    (RESULTS / "updated_results_statistics.json").write_text(
        json.dumps(statistics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
