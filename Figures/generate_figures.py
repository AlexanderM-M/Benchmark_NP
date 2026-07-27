from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", "/tmp/matplotlib-benchmarking-analysis"
)

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, spearmanr

from analysis_core import (
    BASECALL_LABELS,
    BASECALLS,
    CLASSIFIERS,
    CPG_COL,
    COVERAGE_COL,
    DNA_COL,
    N50_COL,
    SCORE_COLS,
    THRESHOLDS,
    load_raw,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
RESULTS = ROOT / "results"

COL_BASE = {"fast": "#4E79A7", "hac": "#F28E2B", "sup": "#59A14F"}
COL_CLASS = {
    "nanoDx": "#4E79A7",
    "Sturgeon": "#E15759",
    "MethyLYZR": "#59A14F",
    "Any": "#6F4E7C",
}
COL_GREY = "#7A7A7A"
COL_LIGHT = "#D9D9D9"
COL_SWITCH = {
    "upgrade": "#59A14F",
    "downgrade": "#E15759",
    "stable": "#BDBDBD",
}
LABEL_COLS = {
    "nanoDx": "nanoDx_Methylation Class Level",
    "Sturgeon": "Sturgeon_Sturgeon Methylation Class Level",
    "MethyLYZR": "MethyLYZR_MethylYZR Methylation Class Level",
}


def configure_style() -> None:
    OUT.mkdir(exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.titlepad": 9,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "hatch.linewidth": 0.35,
        }
    )


def savefig(fig: plt.Figure, name: str) -> None:
    for extension in ["svg", "pdf", "png"]:
        fig.savefig(
            OUT / f"{name}.{extension}",
            bbox_inches="tight",
        )
    plt.close(fig)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.18,
        1.13,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def panel_label_aligned_x(
    ax: plt.Axes, reference_ax: plt.Axes, label: str
) -> None:
    reference_x = reference_ax.transAxes.transform((-0.18, 1.13))[0]
    label_y = ax.transAxes.transform((-0.18, 1.13))[1]
    x, y = ax.transAxes.inverted().transform((reference_x, label_y))
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def p_to_stars(pvalue: float) -> str:
    if pvalue < 0.0001:
        return "****"
    if pvalue < 0.001:
        return "***"
    if pvalue < 0.01:
        return "**"
    if pvalue < 0.05:
        return "*"
    return ""


def add_sig_bar(
    ax: plt.Axes, x1: float, x2: float, y: float, text: str
) -> None:
    ax.plot(
        [x1, x1, x2, x2],
        [y, y * 1.08, y * 1.08, y],
        color="#444444",
        lw=0.8,
    )
    ax.text(
        (x1 + x2) / 2,
        y * 1.10,
        text,
        ha="center",
        va="bottom",
        fontsize=9,
    )


def draw_grouped_bars(ax: plt.Axes, df: pd.DataFrame) -> None:
    rows = []
    for _, row in df.iterrows():
        rows.extend(
            [
                {
                    "basecall": row["basecall"],
                    "group": "nanoDx",
                    "pct": row["nanoDx_pct"],
                },
                {
                    "basecall": row["basecall"],
                    "group": "Sturgeon",
                    "pct": row["Sturgeon_pct"],
                },
                {
                    "basecall": row["basecall"],
                    "group": "MethyLYZR",
                    "pct": row["MethyLYZR_pct"],
                },
                {
                    "basecall": row["basecall"],
                    "group": "Any",
                    "pct": row["any_classifier_pct"],
                },
            ]
        )
    plot = pd.DataFrame(rows)
    groups = ["nanoDx", "Sturgeon", "MethyLYZR", "Any"]
    x = np.arange(len(groups))
    width = 0.23
    for index, basecall in enumerate(BASECALLS):
        values = [
            plot[
                (plot["group"] == group)
                & (plot["basecall"] == basecall)
            ]["pct"].iloc[0]
            for group in groups
        ]
        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width=width,
            color=COL_BASE[basecall],
            label=BASECALL_LABELS[basecall],
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.2,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Classifiable samples (%)")
    ax.legend(
        frameon=False,
        ncols=3,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
    )


def exact_mcnemar_tests(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [("fast", "hac"), ("fast", "sup"), ("hac", "sup")]
    outcomes = {
        classifier: f"class_{classifier}"
        for classifier in CLASSIFIERS
    }
    outcomes["Any"] = "any_classified"
    for outcome, column in outcomes.items():
        pivot = raw.pivot_table(
            index="Metadata_SampleID",
            columns="basecall",
            values=column,
            aggfunc="first",
        )
        for left, right in pairs:
            paired = pivot[[left, right]].dropna()
            upgraded = int(((~paired[left]) & paired[right]).sum())
            downgraded = int((paired[left] & (~paired[right])).sum())
            discordant = upgraded + downgraded
            pvalue = (
                binomtest(
                    min(upgraded, downgraded),
                    discordant,
                    p=0.5,
                    alternative="two-sided",
                ).pvalue
                if discordant
                else 1.0
            )
            rows.append(
                {
                    "classifier": outcome,
                    "comparison": f"{left}_to_{right}",
                    "upgraded_n": upgraded,
                    "downgraded_n": downgraded,
                    "exact_mcnemar_p": pvalue,
                }
            )
    return pd.DataFrame(rows)


def csf_classification_composition(raw: pd.DataFrame) -> pd.DataFrame:
    """Summarize each classifiable CSF sample once per basecaller."""
    rows = []
    csf = raw[raw["tissue_group"] == "CSF"]
    control_tokens = ("contr", "control", "inflam", "react")

    for basecall in BASECALLS:
        subset = csf[csf["basecall"] == basecall]
        categories = []
        for _, sample in subset.iterrows():
            control_like_calls = []
            for classifier in CLASSIFIERS:
                score = sample[SCORE_COLS[classifier]]
                if pd.notna(score) and score >= THRESHOLDS[classifier]:
                    label = str(sample[LABEL_COLS[classifier]]).lower()
                    control_like_calls.append(
                        any(token in label for token in control_tokens)
                    )

            if not control_like_calls:
                continue
            if all(control_like_calls):
                categories.append("Control / inflammatory")
            elif any(control_like_calls):
                categories.append("Mixed classifier calls")
            else:
                categories.append("Other class")

        counts = pd.Series(categories).value_counts()
        total = len(categories)
        total_csf = len(subset)
        control_n = int(counts.get("Control / inflammatory", 0))
        other_n = int(counts.get("Other class", 0))
        mixed_n = int(counts.get("Mixed classifier calls", 0))
        rows.append(
            {
                "basecall": basecall,
                "total_csf_n": total_csf,
                "control_inflammatory_n": control_n,
                "other_class_n": other_n,
                "mixed_calls_n": mixed_n,
                "total_classified_n": total,
                "control_inflammatory_pct": (
                    100 * control_n / total
                    if total
                    else np.nan
                ),
                "control_inflammatory_all_csf_pct": (
                    100 * control_n / total_csf
                ),
                "other_class_all_csf_pct": (
                    100 * (other_n + mixed_n) / total_csf
                ),
                "any_classified_pct": 100 * total / total_csf,
            }
        )
    return pd.DataFrame(rows)


def figure_1_basecaller_yield(raw: pd.DataFrame) -> None:
    complementarity = pd.read_csv(
        RESULTS / "classifier_complementarity.csv"
    )
    transitions = pd.read_csv(
        RESULTS / "any_classifier_transition_summary.csv"
    )
    tissue = pd.read_csv(RESULTS / "tissue_classifier_summary.csv")
    stability = pd.read_csv(RESULTS / "basecaller_stability.csv")

    fig = plt.figure(figsize=(7.8, 6.2))
    grid = fig.add_gridspec(2, 2, wspace=0.40, hspace=0.38)
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    ax3 = fig.add_subplot(grid[1, 0])
    ax4 = fig.add_subplot(grid[1, 1])

    draw_grouped_bars(ax1, complementarity)
    panel_label(ax1, "a")

    labels = ["FAST to HAC", "FAST to SUP", "HAC to SUP"]
    bottom = np.zeros(len(labels))
    parts = [
        ("stable_unclassified_n", "Stable unclassified", "#E6E6E6"),
        ("downgraded_n", "Downgraded", COL_SWITCH["downgrade"]),
        ("upgraded_n", "Upgraded", COL_SWITCH["upgrade"]),
        ("stable_classified_n", "Stable classified", "#9E9E9E"),
    ]
    for column, label, color in parts:
        values = transitions[column].to_numpy()
        ax2.bar(
            labels,
            values,
            bottom=bottom,
            color=color,
            label=label,
        )
        bottom += values
    ax2.set_ylabel("Samples (n)")
    ax2.set_ylim(0, 125)
    ax2.tick_params(axis="x", rotation=25)
    ax2.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0,
    )
    panel_label(ax2, "b")

    csf_composition = csf_classification_composition(raw)
    csf_by_basecall = csf_composition.set_index("basecall").reindex(
        BASECALLS
    )
    csf_positions = np.arange(len(BASECALLS), dtype=float)
    fresh_positions = csf_positions + len(BASECALLS) + 1
    non_tumor_pct = csf_by_basecall[
        "control_inflammatory_all_csf_pct"
    ].to_numpy()
    tumor_pct = csf_by_basecall["other_class_all_csf_pct"].to_numpy()
    fresh_pct = np.array(
        [
            tissue[
                (tissue["basecall"] == basecall)
                & (tissue["tissue_group"] == "Fresh tissue")
            ]["any_classifier_pct"].iloc[0]
            for basecall in BASECALLS
        ]
    )

    ax3.bar(
        csf_positions,
        non_tumor_pct,
        width=0.62,
        color="#8FBBD9",
        edgecolor="none",
        linewidth=0,
        label="CO/Infl",
    )
    ax3.bar(
        csf_positions,
        tumor_pct,
        width=0.62,
        bottom=non_tumor_pct,
        color="#E29A55",
        edgecolor="none",
        linewidth=0,
        label="Tumor",
    )
    ax3.bar(
        fresh_positions,
        fresh_pct,
        width=0.62,
        color=[COL_BASE[basecall] for basecall in BASECALLS],
        edgecolor="none",
        linewidth=0,
    )
    for xpos, lower, upper in zip(
        csf_positions,
        non_tumor_pct,
        tumor_pct,
    ):
        ax3.text(
            xpos,
            lower + upper + 1.8,
            f"{lower + upper:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    for xpos, value in zip(fresh_positions, fresh_pct):
        ax3.text(
            xpos,
            value + 1.8,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax3.set_xticks(np.concatenate([csf_positions, fresh_positions]))
    ax3.set_xticklabels(
        [BASECALL_LABELS[basecall] for basecall in BASECALLS] * 2,
        rotation=25,
    )
    ax3.text(
        csf_positions.mean(),
        -0.19,
        "CSF",
        transform=ax3.get_xaxis_transform(),
        ha="center",
        va="top",
    )
    ax3.text(
        fresh_positions.mean(),
        -0.19,
        "Fresh tissue",
        transform=ax3.get_xaxis_transform(),
        ha="center",
        va="top",
    )
    ax3.axvline(
        (csf_positions[-1] + fresh_positions[0]) / 2,
        color="#BDBDBD",
        lw=0.7,
        ymin=0,
        ymax=0.94,
    )
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Any-classifier yield (%)")
    ax3.legend(
        frameon=False,
        loc="upper left",
    )
    panel_label(ax3, "c")
    csf_composition.to_csv(
        OUT / "figure_1c_csf_classification_composition.csv",
        index=False,
    )

    correlation_columns = [
        "spearman_fast_hac",
        "spearman_fast_sup",
        "spearman_hac_sup",
    ]
    matrix = stability[correlation_columns].to_numpy()
    image = ax4.imshow(
        matrix,
        cmap="YlGnBu",
        vmin=0.7,
        vmax=1.0,
        aspect="auto",
    )
    ax4.set_yticks(np.arange(len(stability)))
    ax4.set_yticklabels(stability["classifier"])
    ax4.set_xticks(np.arange(3))
    ax4.set_xticklabels(
        ["FAST-HAC", "FAST-SUP", "HAC-SUP"],
        rotation=25,
        ha="right",
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax4.text(
                column,
                row,
                f"{matrix[row, column]:.3f}",
                ha="center",
                va="center",
                fontsize=8,
            )
    fig.colorbar(
        image,
        ax=ax4,
        fraction=0.046,
        pad=0.04,
        label="Spearman rho",
    )
    panel_label(ax4, "d")

    exact_mcnemar_tests(raw).to_csv(
        OUT / "figure_1a_mcnemar_tests.csv",
        index=False,
    )
    savefig(fig, "figure_1_basecaller_yield")


def figure_2_operating_range(raw: pd.DataFrame) -> None:
    df = raw.copy()
    fig = plt.figure(figsize=(7.2, 6.4))
    grid = fig.add_gridspec(2, 2, wspace=0.34, hspace=0.44)
    ax1_shared = fig.add_subplot(grid[0, 0], frameon=False)
    ax1_shared.tick_params(
        labelcolor="none",
        top=False,
        bottom=False,
        left=False,
        right=False,
    )
    ax1_shared.set_xlabel("CpG sites (log scale)", labelpad=8)
    ax1_shared.set_ylabel("Coverage after QC (log scale)", labelpad=2)
    panel_a_grid = grid[0, 0].subgridspec(2, 3, wspace=0.08, hspace=0.12)
    ax1_facets = []
    for row_index in range(2):
        row_axes = []
        for column_index in range(len(BASECALLS)):
            share_ax = ax1_facets[0][0] if ax1_facets else None
            row_axes.append(
                fig.add_subplot(
                    panel_a_grid[row_index, column_index],
                    sharex=share_ax,
                    sharey=share_ax,
                )
            )
        ax1_facets.append(row_axes)
    ax2_shared = fig.add_subplot(grid[0, 1], frameon=False)
    ax2_shared.tick_params(
        labelcolor="none",
        top=False,
        bottom=False,
        left=False,
        right=False,
    )
    ax2_shared.set_xlabel("CpG sites (log scale)", labelpad=8)
    ax2_shared.set_ylabel("Any-classifier success (%)", labelpad=8)
    panel_b_grid = grid[0, 1].subgridspec(2, 1, hspace=0.12)
    ax2_facets = []
    for row_index in range(2):
        share_ax = ax2_facets[0] if ax2_facets else None
        ax2_facets.append(
            fig.add_subplot(
                panel_b_grid[row_index, 0],
                sharex=share_ax,
                sharey=share_ax,
            )
        )
    ax3_shared = fig.add_subplot(grid[1, 0], frameon=False)
    ax3_shared.tick_params(
        labelcolor="none",
        top=False,
        bottom=False,
        left=False,
        right=False,
    )
    ax3_shared.set_xlabel("N50", labelpad=8)
    ax3_shared.set_ylabel("CpG sites", labelpad=10)
    panel_c_grid = grid[1, 0].subgridspec(1, 3, wspace=0.08)
    ax3_facets = []
    for column_index in range(len(BASECALLS)):
        share_ax = ax3_facets[0] if ax3_facets else None
        ax3_facets.append(
            fig.add_subplot(
                panel_c_grid[0, column_index],
                sharex=share_ax,
                sharey=share_ax,
            )
        )
    ax4 = fig.add_subplot(grid[1, 1])

    # Log axes require strictly positive observations. Zero-coverage samples are
    # retained in modeling through explicit transformations, but cannot be placed
    # on an unmodified logarithmic axis.
    panel_a = df[
        df[CPG_COL].notna()
        & df[COVERAGE_COL].notna()
        & (df[CPG_COL] > 0)
        & (df[COVERAGE_COL] > 0)
    ]
    for row_index, tissue_group in enumerate(["Fresh tissue", "CSF"]):
        for column_index, basecall in enumerate(BASECALLS):
            ax1 = ax1_facets[row_index][column_index]
            basecall_panel = panel_a[
                (panel_a["basecall"] == basecall)
                & (panel_a["tissue_group"] == tissue_group)
            ]
            for classified, color, label, zorder in [
                (False, COL_LIGHT, "Unclass.", 1),
                (True, "#2F4B7C", "Class.", 2),
            ]:
                subset = basecall_panel[
                    basecall_panel["any_classified"] == classified
                ]
                ax1.scatter(
                    subset[CPG_COL],
                    subset[COVERAGE_COL],
                    s=11,
                    alpha=0.75,
                    color=color,
                    edgecolor="white",
                    linewidth=0.25,
                    label=label if (row_index, column_index) == (0, 0) else None,
                    zorder=zorder,
                )
            ax1.set_xscale("log")
            ax1.set_yscale("log")
            ax1.xaxis.set_minor_locator(mpl.ticker.NullLocator())
            ax1.yaxis.set_minor_locator(mpl.ticker.NullLocator())
            if row_index == 0:
                ax1.set_title(BASECALL_LABELS[basecall], pad=3)
                ax1.tick_params(axis="x", labelbottom=False)
            if column_index:
                ax1.tick_params(axis="y", labelleft=False)
            if column_index == 0:
                ax1.text(
                    0.04,
                    0.90,
                    tissue_group,
                    transform=ax1.transAxes,
                    ha="left",
                    va="center",
                    fontsize=6.5,
                )
    ax1_shared.scatter(
        0.30,
        1.16,
        s=9,
        color=COL_LIGHT,
        edgecolor="white",
        linewidth=0.25,
        transform=ax1_shared.transAxes,
        clip_on=False,
    )
    ax1_shared.text(
        0.33,
        1.16,
        "Unclassified",
        transform=ax1_shared.transAxes,
        ha="left",
        va="center",
        fontsize=5.5,
    )
    ax1_shared.text(
        0.56,
        1.16,
        "/",
        transform=ax1_shared.transAxes,
        ha="center",
        va="center",
        fontsize=5.5,
    )
    ax1_shared.text(
        0.595,
        1.16,
        "Classified",
        transform=ax1_shared.transAxes,
        ha="left",
        va="center",
        fontsize=5.5,
    )
    ax1_shared.scatter(
        0.78,
        1.16,
        s=9,
        color="#2F4B7C",
        edgecolor="white",
        linewidth=0.25,
        transform=ax1_shared.transAxes,
        clip_on=False,
    )
    panel_label(ax1_shared, "a")

    for row_index, tissue_group in enumerate(["Fresh tissue", "CSF"]):
        ax2 = ax2_facets[row_index]
        for basecall in BASECALLS:
            subset = df[
                (df["basecall"] == basecall)
                & (df["tissue_group"] == tissue_group)
            ][[CPG_COL, "any_classified"]].dropna()
            subset = subset[subset[CPG_COL] > 0].copy()
            subset["log_cpg"] = np.log10(subset[CPG_COL])
            bins = pd.qcut(
                subset["log_cpg"],
                q=5,
                duplicates="drop",
            )
            binned = subset.groupby(bins, observed=True).agg(
                x=("log_cpg", "mean"),
                y=("any_classified", "mean"),
                n=("any_classified", "size"),
            )
            ax2.plot(
                10 ** binned["x"],
                binned["y"] * 100,
                color=COL_BASE[basecall],
                lw=1.8,
                label=BASECALL_LABELS[basecall],
            )
            ax2.scatter(
                10 ** binned["x"],
                binned["y"] * 100,
                s=np.clip(binned["n"] * 2, 18, 80),
                color=COL_BASE[basecall],
                alpha=0.8,
                edgecolor="white",
                linewidth=0.4,
            )
        ax2.axhline(90, color=COL_GREY, lw=0.8, ls="--")
        ax2.set_xscale("log")
        ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax2.set_ylim(0, 105)
        if row_index == 0:
            ax2.tick_params(axis="x", labelbottom=False)
        ax2.text(
            0.03,
            0.98 if tissue_group == "Fresh tissue" else 0.91,
            tissue_group,
            transform=ax2.transAxes,
            ha="left",
            va="center",
            fontsize=7,
        )
    ax2_facets[1].legend(frameon=False, loc="lower left")
    panel_label(ax2_shared, "b")

    panel_c = df[
        df["technical_qc_valid"]
        & df[[N50_COL, CPG_COL]].notna().all(axis=1)
        & (df[N50_COL] > 0)
        & (df[CPG_COL] > 0)
    ]
    panel_c_hac = panel_c[panel_c["basecall"] == "hac"]
    rho, rho_p = spearmanr(panel_c_hac[N50_COL], panel_c_hac[CPG_COL])
    for column_index, basecall in enumerate(BASECALLS):
        ax3 = ax3_facets[column_index]
        basecall_panel = panel_c[panel_c["basecall"] == basecall]
        for tissue_group, marker, color in [
            ("CSF", "o", "#4E79A7"),
            ("Fresh tissue", "s", "#F28E2B"),
        ]:
            subset = basecall_panel[
                basecall_panel["tissue_group"] == tissue_group
            ]
            ax3.scatter(
                subset[N50_COL],
                subset[CPG_COL],
                s=25,
                marker=marker,
                color=color,
                alpha=0.75,
                edgecolor="white",
                linewidth=0.3,
                label=tissue_group,
            )
        ax3.set_xscale("log")
        ax3.set_yscale("log")
        ax3.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax3.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax3.set_title(BASECALL_LABELS[basecall], pad=3)
        if column_index:
            ax3.tick_params(axis="y", labelleft=False)
    for y_value, marker, color, label in [
        (0.66, "o", "#4E79A7", "CSF"),
        (0.34, "s", "#F28E2B", "Fresh tissue"),
    ]:
        ax3_facets[-1].scatter(
            0.96,
            y_value,
            s=25,
            marker=marker,
            color=color,
            alpha=0.75,
            edgecolor="white",
            linewidth=0.3,
            transform=ax3_facets[-1].transAxes,
            clip_on=False,
        )
        ax3_facets[-1].text(
            1.04,
            y_value,
            label,
            rotation=270,
            transform=ax3_facets[-1].transAxes,
            ha="center",
            va="center",
            fontsize=6.5,
        )
    panel_label(ax3_shared, "c")

    panel_d = df[df[DNA_COL].notna() & (df[DNA_COL] > 0)].copy()
    positions = []
    values = []
    colors = []
    for tissue_index, tissue_group in enumerate(
        ["CSF", "Fresh tissue"]
    ):
        for class_index, classified in enumerate([False, True]):
            subset = panel_d[
                (panel_d["basecall"] == "hac")
                & (panel_d["tissue_group"] == tissue_group)
                & (panel_d["any_classified"] == classified)
            ][DNA_COL].dropna()
            positions.append(tissue_index * 3 + class_index)
            values.append(subset)
            colors.append(
                COL_LIGHT if not classified else "#2F4B7C"
            )
    boxplot = ax4.boxplot(
        values,
        positions=positions,
        widths=0.6,
        patch_artist=True,
        showfliers=False,
    )
    for patch, color in zip(boxplot["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor("#444444")
    for part in ["whiskers", "caps", "medians"]:
        for item in boxplot[part]:
            item.set_color("#444444")
    generator = np.random.default_rng(7)
    for position, observations, color in zip(
        positions, values, colors
    ):
        ax4.scatter(
            position + generator.normal(0, 0.06, len(observations)),
            observations,
            s=14,
            color=color,
            alpha=0.6,
            edgecolor="white",
            linewidth=0.2,
        )
    csf_values = panel_d[
        (panel_d["basecall"] == "hac")
        & (panel_d["tissue_group"] == "CSF")
    ][DNA_COL].dropna()
    tissue_values = panel_d[
        (panel_d["basecall"] == "hac")
        & (panel_d["tissue_group"] == "Fresh tissue")
    ][DNA_COL].dropna()
    dna_p = np.nan
    if len(csf_values) and len(tissue_values):
        dna_p = mannwhitneyu(
            csf_values,
            tissue_values,
            alternative="two-sided",
        ).pvalue
        stars = p_to_stars(dna_p)
        if stars:
            y_significance = (
                max(csf_values.max(), tissue_values.max()) * 1.45
            )
            add_sig_bar(
                ax4,
                min(positions[:2]),
                max(positions[2:]),
                y_significance,
                stars,
            )
    ax4.set_yscale("log")
    ax4.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax4.set_xticks([0.5, 3.5])
    ax4.set_xticklabels(["CSF", "Fresh tissue"])
    ax4.set_ylabel("DNA Input (ng)")
    ax4.set_xlabel("Unclassified/Classified")
    panel_label(ax4, "d")

    pd.DataFrame(
        [
            {
                "metric": "panel_a_positive_observations",
                "value": len(panel_a),
            },
            {
                "metric": "panel_c_qc_valid_hac_observations",
                "value": len(panel_c),
            },
            {"metric": "panel_c_spearman_rho", "value": rho},
            {"metric": "panel_c_spearman_p", "value": rho_p},
            {"metric": "panel_d_dna_mannwhitney_p", "value": dna_p},
        ]
    ).to_csv(OUT / "figure_2_statistics.csv", index=False)
    savefig(fig, "figure_2_operating_range")


def figure_3_complementarity(raw: pd.DataFrame | None = None) -> None:
    if raw is None:
        raw = load_raw()

    fig = plt.figure(figsize=(7.2, 5.8))
    grid = fig.add_gridspec(2, 2, wspace=0.34, hspace=0.45)
    panel_a_grid = grid[0, 0].subgridspec(1, 2, wspace=0.12)
    ax1_facets = []
    for index in range(2):
        share_ax = ax1_facets[0] if ax1_facets else None
        ax1_facets.append(
            fig.add_subplot(
                panel_a_grid[0, index],
                sharey=share_ax,
            )
        )
    panel_b_grid = grid[0, 1].subgridspec(1, 2, wspace=0.12)
    ax2_facets = []
    for index in range(2):
        share_ax = ax2_facets[0] if ax2_facets else None
        ax2_facets.append(
            fig.add_subplot(
                panel_b_grid[0, index],
                sharey=share_ax,
            )
        )
    panel_c_grid = grid[1, :].subgridspec(1, 2, wspace=0.12)
    ax3_facets = []
    for index in range(2):
        share_ax = ax3_facets[0] if ax3_facets else None
        ax3_facets.append(
            fig.add_subplot(
                panel_c_grid[0, index],
                sharey=share_ax,
            )
        )

    categories = [
        ("none_n", "None", "#E6E6E6"),
        ("exactly_1_n", "One", "#A6CEE3"),
        ("exactly_2_n", "Two", "#FDBF6F"),
        ("all_3_n", "Three", "#1B9E77"),
    ]

    class_cols = [f"class_{classifier}" for classifier in CLASSIFIERS]
    panel_a_rows = []
    for tissue_group in ["Fresh tissue", "CSF"]:
        for basecall in BASECALLS:
            subset = raw[
                (raw["basecall"] == basecall)
                & (raw["tissue_group"] == tissue_group)
            ]
            count_pos = subset[class_cols].sum(axis=1)
            panel_a_rows.append(
                {
                    "tissue_group": tissue_group,
                    "basecall": basecall,
                    "none_n": int((count_pos == 0).sum()),
                    "exactly_1_n": int((count_pos == 1).sum()),
                    "exactly_2_n": int((count_pos == 2).sum()),
                    "all_3_n": int((count_pos == 3).sum()),
                }
            )
    panel_a = pd.DataFrame(panel_a_rows)

    legend_handles = None
    for ax1, tissue_group in zip(
        ax1_facets,
        ["Fresh tissue", "CSF"],
    ):
        facet = (
            panel_a[panel_a["tissue_group"] == tissue_group]
            .set_index("basecall")
            .reindex(BASECALLS)
        )
        bottom = np.zeros(len(facet))
        x = np.arange(len(facet))
        for column, label, color in categories:
            values = facet[column].to_numpy()
            ax1.bar(
                x,
                values,
                bottom=bottom,
                color=color,
                label=label,
            )
            for x_value, value, lower in zip(x, values, bottom):
                if value >= 7:
                    ax1.text(
                        x_value,
                        lower + value / 2,
                        str(int(value)),
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
            bottom += values
        ax1.set_title(tissue_group, pad=3)
        ax1.set_xticks(x)
        ax1.set_xticklabels(
            [BASECALL_LABELS[basecall] for basecall in BASECALLS],
            rotation=25,
        )
        if ax1 is ax1_facets[0]:
            ax1.set_ylabel("Samples (n)")
            legend_handles = ax1.get_legend_handles_labels()
        else:
            ax1.tick_params(axis="y", labelleft=False)
    ax1_facets[0].legend(
        *legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncols=2,
    )
    panel_label(ax1_facets[0], "a")

    unique_classifiers = ["nanoDx", "Sturgeon", "MethyLYZR"]
    unique_labels = ["nanoDx", "Sturgeon", "Methylyzr"]
    width = 0.23
    for ax2, tissue_group in zip(
        ax2_facets,
        ["Fresh tissue", "CSF"],
    ):
        facet = raw[raw["tissue_group"] == tissue_group]
        for index, basecall in enumerate(BASECALLS):
            subset = facet[facet["basecall"] == basecall]
            count_pos = subset[class_cols].sum(axis=1)
            values = [
                int(
                    (
                        subset[f"class_{classifier}"]
                        & (count_pos == 1)
                    ).sum()
                )
                for classifier in unique_classifiers
            ]
            ax2.bar(
                np.arange(3) + (index - 1) * width,
                values,
                width=width,
                color=COL_BASE[basecall],
                label=BASECALL_LABELS[basecall],
            )
        ax2.set_title(tissue_group, pad=3)
        ax2.set_xticks(np.arange(3))
        ax2.set_xticklabels(
            unique_labels,
            rotation=20,
            ha="right",
        )
        if ax2 is ax2_facets[0]:
            ax2.set_ylabel("Unique classifications (n)")
        else:
            ax2.tick_params(axis="y", labelleft=False)
    ax2_facets[0].legend(
        frameon=False,
        loc="upper left",
    )
    panel_label(ax2_facets[0], "b")

    pattern_groups = [
        ("nSM", {"nanoDx", "Sturgeon", "MethyLYZR"}),
        ("SM", {"Sturgeon", "MethyLYZR"}),
        ("Sn", {"Sturgeon", "nanoDx"}),
        ("nM", {"nanoDx", "MethyLYZR"}),
        ("n", {"nanoDx"}),
        ("M", {"MethyLYZR"}),
        ("S", {"Sturgeon"}),
        ("None", set()),
    ]
    x = np.arange(len(pattern_groups))
    width = 0.23
    for ax3, tissue_group in zip(
        ax3_facets,
        ["CSF", "Fresh tissue"],
    ):
        facet = raw[raw["tissue_group"] == tissue_group]
        for index, basecall in enumerate(BASECALLS):
            subset = facet[facet["basecall"] == basecall]
            values = []
            for _, present_classifiers in pattern_groups:
                mask = pd.Series(True, index=subset.index)
                for classifier in CLASSIFIERS:
                    if classifier in present_classifiers:
                        mask &= subset[f"class_{classifier}"]
                    else:
                        mask &= ~subset[f"class_{classifier}"]
                values.append(int(mask.sum()))
            ax3.bar(
                x + (index - 1) * width,
                values,
                width=width,
                color=COL_BASE[basecall],
                label=BASECALL_LABELS[basecall],
            )
        ax3.set_title(tissue_group, pad=3)
        ax3.set_xticks(x)
        ax3.set_xticklabels([label for label, _ in pattern_groups])
        if ax3 is ax3_facets[0]:
            ax3.set_ylabel("Samples (n)")
        else:
            ax3.tick_params(axis="y", labelleft=False)
    ax3_facets[1].legend(
        frameon=False,
        ncols=3,
        loc="upper right",
    )
    reference_x = ax1_facets[0].transAxes.transform((-0.18, 1.13))[0]
    label_x = ax3_facets[0].transData.inverted().transform(
        (reference_x, 0)
    )[0]
    ax3_facets[0].text(
        label_x,
        26.0,
        "c",
        fontsize=11,
        fontweight="bold",
        va="bottom",
        ha="left",
    )
    savefig(fig, "figure_3_complementarity")


def figure_4_threshold_switching(raw: pd.DataFrame) -> None:
    switch = pd.read_csv(RESULTS / "switch_sample_details.csv")

    fig = plt.figure(figsize=(7.2, 6.1))
    grid = fig.add_gridspec(2, 2, wspace=0.34, hspace=0.45)
    tissue_groups = ["CSF", "Fresh tissue"]

    def tissue_facets(spec: mpl.gridspec.SubplotSpec) -> list[plt.Axes]:
        subgrid = spec.subgridspec(1, 2, wspace=0.16)
        axes = []
        for index in range(2):
            share_ax = axes[0] if axes else None
            axes.append(fig.add_subplot(subgrid[0, index], sharey=share_ax))
        return axes

    def shared_xlabel(
        axes: list[plt.Axes], label: str, offset: float = 0.055
    ) -> None:
        boxes = [ax.get_position() for ax in axes]
        fig.text(
            (min(box.x0 for box in boxes) + max(box.x1 for box in boxes)) / 2,
            min(box.y0 for box in boxes) - offset,
            label,
            ha="center",
            va="top",
            fontsize=mpl.rcParams["axes.labelsize"],
        )

    ax1_facets = tissue_facets(grid[0, 0])
    ax2_facets = tissue_facets(grid[0, 1])
    ax3_facets = tissue_facets(grid[1, 0])
    ax4_facets = tissue_facets(grid[1, 1])

    pairs = ["fast_to_hac", "fast_to_sup", "hac_to_sup"]
    pair_labels = ["FAST to HAC", "FAST to SUP", "HAC to SUP"]
    x = np.arange(len(CLASSIFIERS))
    width = 0.23
    for ax1, tissue_group in zip(ax1_facets, tissue_groups):
        tissue_raw = raw[raw["tissue_group"] == tissue_group]
        for index, pair in enumerate(pairs):
            left, right = pair.split("_to_")
            values = []
            for classifier in CLASSIFIERS:
                status = tissue_raw.pivot_table(
                    index="Metadata_SampleID",
                    columns="basecall",
                    values=f"class_{classifier}",
                    aggfunc="first",
                )
                left_class = status[left].fillna(False)
                right_class = status[right].fillna(False)
                upgraded = (~left_class) & right_class
                downgraded = left_class & (~right_class)
                values.append(int(upgraded.sum() - downgraded.sum()))
            ax1.bar(
                x + (index - 1) * width,
                values,
                width=width,
                color=COL_BASE[BASECALLS[index]],
                label=pair_labels[index],
            )
        ax1.axhline(0, color="#444444", lw=0.8)
        ax1.set_ylim(-1.3, 8.0)
        ax1.set_title(tissue_group, pad=3)
        ax1.set_xticks(x)
        ax1.set_xticklabels(
            CLASSIFIERS,
            rotation=25,
            ha="right",
            fontsize=7,
        )
        if ax1 is ax1_facets[0]:
            ax1.set_ylabel("Net classified samples (n)")
            ax1.legend(frameon=False, loc="upper right")
        else:
            ax1.tick_params(axis="y", labelleft=False)
    panel_label(ax1_facets[0], "a")

    shift_pairs = [("fast", "hac"), ("fast", "sup")]
    shift_pair_labels = ["hac-fast", "sup-fast"]
    plot_rows = []
    for tissue_group in tissue_groups:
        tissue_raw = raw[raw["tissue_group"] == tissue_group]
        for classifier, score_col in SCORE_COLS.items():
            pivot = tissue_raw.pivot_table(
                index="Metadata_SampleID",
                columns="basecall",
                values=score_col,
                aggfunc="first",
            )
            for (left, right), label in zip(shift_pairs, shift_pair_labels):
                delta = (pivot[right] - pivot[left]).dropna()
                plot_rows.append(
                    {
                        "tissue_group": tissue_group,
                        "classifier": classifier,
                        "pair": label,
                        "median_delta": float(delta.median()),
                        "iqr_low": float(delta.quantile(0.25)),
                        "iqr_high": float(delta.quantile(0.75)),
                    }
                )
    shift_plot = pd.DataFrame(plot_rows)
    y_labels = [
        f"{classifier}\n{pair}"
        for classifier in CLASSIFIERS
        for pair in ["sup-fast", "hac-fast"]
    ]
    y_lookup = {label: index for index, label in enumerate(y_labels)}
    for ax2, tissue_group in zip(ax2_facets, tissue_groups):
        plot = shift_plot[shift_plot["tissue_group"] == tissue_group].copy()
        plot["label"] = [
            f"{classifier}\n{pair}"
            for classifier, pair in zip(plot["classifier"], plot["pair"])
        ]
        plot["y"] = plot["label"].map(y_lookup)
        colors = [COL_CLASS[classifier] for classifier in plot["classifier"]]
        ax2.hlines(
            plot["y"],
            plot["iqr_low"],
            plot["iqr_high"],
            color=colors,
            lw=3,
            alpha=0.75,
        )
        ax2.scatter(
            plot["median_delta"],
            plot["y"],
            color=colors,
            s=38,
            zorder=3,
        )
        ax2.axvline(0, color="#444444", lw=0.8, ls="--")
        ax2.set_title(tissue_group, pad=3)
        ax2.set_yticks(np.arange(len(y_labels)))
        ax2.set_yticklabels(y_labels, fontsize=7.5)
        if ax2 is not ax2_facets[0]:
            ax2.tick_params(axis="y", labelleft=False)
    x_min = min(float(shift_plot["iqr_low"].min()), 0.0)
    x_max = max(float(shift_plot["iqr_high"].max()), 0.0)
    x_pad = (x_max - x_min) * 0.08
    for ax2 in ax2_facets:
        ax2.set_xlim(x_min - x_pad, x_max + x_pad)
    shared_xlabel(ax2_facets, "Score delta, median and IQR", offset=0.052)
    panel_label(ax2_facets[0], "b")

    sample_tissue = (
        raw[["Metadata_SampleID", "tissue_group"]]
        .drop_duplicates()
        .set_index("Metadata_SampleID")["tissue_group"]
    )
    switch["tissue_group"] = switch["sample_id"].map(sample_tissue)
    switch_mode_rows = []
    for _, row in switch.iterrows():
        left, right = row["pair"].split("_to_")
        for basecall in [left, right]:
            switch_mode_rows.append(
                {
                    "tissue_group": row["tissue_group"],
                    "classifier": row["classifier"],
                    "basecall": basecall,
                    "direction": row["direction"],
                }
            )
    switch_mode = pd.DataFrame(switch_mode_rows)
    switch_counts = (
        switch_mode.groupby(["classifier", "basecall", "direction"])
        .size()
        .unstack(fill_value=0)
    )
    group_gap = 1.15
    positions = []
    classifier_centers = []
    for classifier_index, classifier in enumerate(CLASSIFIERS):
        start = classifier_index * (len(BASECALLS) + group_gap)
        classifier_centers.append(start + (len(BASECALLS) - 1) / 2)
        for basecall_index, _ in enumerate(BASECALLS):
            positions.append(start + basecall_index)
    positions = np.array(positions)
    for ax3, tissue_group in zip(ax3_facets, tissue_groups):
        tissue_switch = switch_mode[switch_mode["tissue_group"] == tissue_group]
        switch_counts = (
            tissue_switch.groupby(["classifier", "basecall", "direction"])
            .size()
            .unstack(fill_value=0)
        )
        bottom = np.zeros(len(positions))
        for direction, color in [
            ("upgrade", COL_SWITCH["upgrade"]),
            ("downgrade", COL_SWITCH["downgrade"]),
        ]:
            values = []
            for classifier in CLASSIFIERS:
                for basecall in BASECALLS:
                    try:
                        values.append(
                            switch_counts.loc[(classifier, basecall), direction]
                        )
                    except KeyError:
                        values.append(0)
            values = np.array(values)
            ax3.bar(
                positions,
                values,
                bottom=bottom,
                width=0.72,
                color=color,
                label=direction.capitalize(),
            )
            bottom += values
        ax3.set_title(tissue_group, pad=3)
        ax3.set_xticks(positions)
        ax3.set_xticklabels(
            [
                BASECALL_LABELS[basecall]
                for _ in CLASSIFIERS
                for basecall in BASECALLS
            ],
            fontsize=4.8,
            rotation=60,
            ha="right",
        )
        bracket_y = -0.22
        bracket_drop = 0.035
        for center, classifier in zip(classifier_centers, CLASSIFIERS):
            left = center - (len(BASECALLS) - 1) / 2 - 0.36
            right = center + (len(BASECALLS) - 1) / 2 + 0.36
            ax3.plot(
                [left, left, right, right],
                [
                    bracket_y,
                    bracket_y - bracket_drop,
                    bracket_y - bracket_drop,
                    bracket_y,
                ],
                transform=ax3.get_xaxis_transform(),
                color="#444444",
                lw=0.8,
                clip_on=False,
            )
            ax3.text(
                center,
                -0.25,
                classifier,
                transform=ax3.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=4.6,
                rotation=20,
            )
        if ax3 is ax3_facets[0]:
            ax3.set_ylabel("Switching events (n)")
        else:
            ax3.tick_params(axis="y", labelleft=False)
    ax3_facets[1].legend(frameon=False, loc="upper right")
    panel_label(ax3_facets[0], "c")

    distances = []
    for classifier, score_col in SCORE_COLS.items():
        subset = raw[raw[score_col].notna()].copy()
        subset["distance"] = (
            subset[score_col] - THRESHOLDS[classifier]
        ).abs()
        status = subset.pivot_table(
            index="Metadata_SampleID",
            columns="basecall",
            values=f"class_{classifier}",
            aggfunc="first",
        )
        tissue_by_sample = subset.groupby("Metadata_SampleID")[
            "tissue_group"
        ].first()
        switched_ids = status[status.nunique(axis=1) > 1].index
        minimum_distance = subset.groupby(
            "Metadata_SampleID"
        )["distance"].min()
        distances.append(
            pd.DataFrame(
                {
                    "classifier": classifier,
                    "distance": minimum_distance,
                    "tissue_group": tissue_by_sample.reindex(
                        minimum_distance.index
                    ),
                    "switched": minimum_distance.index.isin(
                        switched_ids
                    ),
                }
            )
        )
    distance_df = pd.concat(distances)
    positions = []
    colors = []
    for classifier_index, classifier in enumerate(CLASSIFIERS):
        for switch_index, switched in enumerate([False, True]):
            positions.append(classifier_index * 3 + switch_index)
            colors.append(
                COL_LIGHT if not switched else "#E15759"
            )
    for ax4, tissue_group in zip(ax4_facets, tissue_groups):
        values = []
        for classifier in CLASSIFIERS:
            for switched in [False, True]:
                observations = distance_df[
                    (distance_df["tissue_group"] == tissue_group)
                    & (distance_df["classifier"] == classifier)
                    & (distance_df["switched"] == switched)
                    & (distance_df["distance"] > 0)
                ]["distance"].dropna()
                values.append(observations)
        boxplot = ax4.boxplot(
            values,
            positions=positions,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
        )
        for patch, color in zip(boxplot["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_edgecolor("#444444")
        for part in ["whiskers", "caps", "medians"]:
            for item in boxplot[part]:
                item.set_color("#444444")
        ax4.set_yscale("log")
        ax4.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax4.set_title(tissue_group, pad=3)
        ax4.set_xticks([0.5, 3.5, 6.5])
        ax4.set_xticklabels(
            CLASSIFIERS,
            rotation=25,
            ha="right",
            fontsize=7,
        )
        if ax4 is ax4_facets[0]:
            ax4.set_ylabel("Minimum distance to threshold")
        else:
            ax4.tick_params(axis="y", labelleft=False)
    for y_pos, label, color in [
        (0.68, "Non-Switcher", COL_LIGHT),
        (0.32, "Switcher", "#E15759"),
    ]:
        ax4_facets[1].add_patch(
            mpl.patches.Rectangle(
                (1.07, y_pos - 0.025),
                0.07,
                0.05,
                transform=ax4_facets[1].transAxes,
                facecolor=color,
                edgecolor="#444444",
                clip_on=False,
            )
        )
        ax4_facets[1].text(
            1.22,
            y_pos,
            label,
            transform=ax4_facets[1].transAxes,
            rotation=270,
            ha="center",
            va="center",
            fontsize=7,
        )
    ax4_facets[1].text(
        1.22,
        0.50,
        "/",
        transform=ax4_facets[1].transAxes,
        rotation=270,
        ha="center",
        va="center",
        fontsize=7,
    )
    panel_label(ax4_facets[0], "d")
    savefig(fig, "figure_4_threshold_switching")


def figure_5_diagnostic_plausibility() -> None:
    histology = pd.read_excel(
        RESULTS / "histology_concordance_summary_tissue_only.xlsx"
    )
    discordant = pd.read_excel(
        RESULTS / "histology_discordant_cases_tissue_only.xlsx"
    )

    fig = plt.figure(figsize=(7.2, 5.8))
    grid = fig.add_gridspec(2, 2, wspace=0.34, hspace=0.45)
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    panel_c_grid = grid[1, :].subgridspec(1, 3, wspace=0.12)
    ax3_facets = []
    for index in range(3):
        share_ax = ax3_facets[0] if ax3_facets else None
        ax3_facets.append(
            fig.add_subplot(
                panel_c_grid[0, index],
                sharey=share_ax,
            )
        )

    x = np.arange(len(CLASSIFIERS))
    width = 0.23
    for index, basecall in enumerate(BASECALLS):
        concordance = [
            100
            - histology[
                (histology["basecall"] == basecall)
                & (histology["classifier"] == classifier)
            ]["discordant_pct"].iloc[0]
            for classifier in CLASSIFIERS
        ]
        ax1.bar(
            x + (index - 1) * width,
            concordance,
            width=width,
            color=COL_BASE[basecall],
            label=BASECALL_LABELS[basecall],
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASSIFIERS)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Major-family concordance (%)")
    panel_label(ax1, "a")

    for index, basecall in enumerate(BASECALLS):
        values = [
            histology[
                (histology["basecall"] == basecall)
                & (histology["classifier"] == classifier)
            ]["discordant_n"].iloc[0]
            for classifier in CLASSIFIERS
        ]
        ax2.bar(
            x + (index - 1) * width,
            values,
            width=width,
            color=COL_BASE[basecall],
            label=BASECALL_LABELS[basecall],
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASSIFIERS)
    ax2.set_ylabel("Discordant tissue cases (n)")
    handles, labels = ax1.get_legend_handles_labels()
    ax2.legend(
        handles,
        labels,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0,
    )
    panel_label(ax2, "b")

    top = (
        discordant.groupby(["classifier", "classifier_family"])
        .size()
        .reset_index(name="n")
        .sort_values(
            ["classifier", "n"],
            ascending=[True, False],
        )
    )
    families = (
        top.groupby("classifier")
        .head(4)["classifier_family"]
        .unique()
        .tolist()
    )
    overall_pivot = (
        discordant[discordant["classifier_family"].isin(families)]
        .groupby(["classifier_family", "classifier"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CLASSIFIERS)
    )
    ordered_families = overall_pivot.sum(axis=1).sort_values(
        ascending=True
    ).index
    for ax3, basecall in zip(ax3_facets, BASECALLS):
        pivot = (
            discordant[
                (discordant["basecall"] == basecall)
                & (discordant["classifier_family"].isin(families))
            ]
            .groupby(["classifier_family", "classifier"])
            .size()
            .unstack(fill_value=0)
            .reindex(index=ordered_families, columns=CLASSIFIERS, fill_value=0)
        )
        y = np.arange(len(pivot))
        left = np.zeros(len(pivot))
        for classifier in CLASSIFIERS:
            values = pivot[classifier].to_numpy()
            ax3.barh(
                y,
                values,
                left=left,
                color=COL_CLASS[classifier],
                label=classifier,
            )
            left += values
        ax3.set_title(BASECALL_LABELS[basecall], pad=3)
        ax3.set_yticks(y)
        ax3.set_yticklabels(
            [family.replace("_", " ") for family in pivot.index]
        )
        if ax3 is not ax3_facets[0]:
            ax3.tick_params(axis="y", labelleft=False)
    ax3_facets[1].set_xlabel("Discordant calls (n)")
    ax3_facets[2].legend(
        frameon=False,
        ncols=1,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0,
    )
    panel_label(ax3_facets[0], "c")
    savefig(fig, "figure_5_diagnostic_plausibility")


def main() -> None:
    configure_style()
    raw = load_raw()
    figure_1_basecaller_yield(raw)
    figure_2_operating_range(raw)
    figure_3_complementarity(raw)
    figure_4_threshold_switching(raw)
    figure_5_diagnostic_plausibility()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
