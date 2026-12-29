"""Draw the six main figures and supplementary CSF plot from aggregate tables."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from matplotlib.patches import Patch, Rectangle
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


def plot(workbook, main):
    parser_sheet = pd.read_excel(workbook, sheet_name=None)
    sheets = {name.split()[0]: sheet for name, sheet in parser_sheet.items()}
    s1, s2, s5, s7, inc, patterns, agg, features, by = [
        sheets["S" + str(n)] for n in (1, 2, 5, 7, 12, 13, 14, 15, 22)
    ]
    main.mkdir(parents=True, exist_ok=False)
    modes = ["fast", "hac", "sup"]
    tools = ["nanoDx", "Sturgeon", "MethyLYZR"]
    cohorts = ["Tissue", "CSF"]
    mpl.rcParams.update(
        {
            "font.family": ["sans-serif"],
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.linewidth": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 0,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": ".08",
        }
    )
    blue, orange, green, red, gray, navy = (
        "#4E79A7",
        "#F28E2B",
        "#59A14F",
        "#E15759",
        "#E6E6E6",
        "#2F4B7C",
    )
    palette = [blue, orange, green]
    comp = [blue, orange, green]

    def save(f, n):
        f.savefig(
            main / f"Figure_{n}.eps",
            format="eps",
            bbox_inches="tight",
            pad_inches=0.08 if n == "S1" else 0.09,
        )
        f.savefig(
            main / f"Figure_{n}.png",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.08 if n == "S1" else 0.09,
        )
        plt.close(f)

    def grid(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=".86", lw=0.5)

    def title(ax, t):
        ax.set_title(t, loc="left", pad=11)

    def stacked(ax, vals, labels, cols, lim, step, lg=True):
        y = np.arange(len(vals))
        left = y * 0
        for i, (legend_label, col) in enumerate(zip(labels, cols)):
            v = np.asarray(vals)[:, i]
            ax.barh(
                y,
                v,
                left=left,
                color=col,
                edgecolor="white",
                lw=0.6,
                height=0.68,
                label=legend_label,
            )
            for j, k in enumerate(v):
                if k:
                    ax.text(
                        left[j] + k / 2,
                        j,
                        str(int(k)),
                        ha="center",
                        va="center",
                        color="white" if col == navy else "black",
                        fontsize=8.7,
                    )
            left = left + v
        ax.set(xlim=(0, lim), ylim=(len(vals) - 0.45, -0.55), xticks=list(range(0, lim + 1, step)))
        if lg:
            ax.legend(
                ncol=len(labels),
                bbox_to_anchor=(0.5, 1.005),
                loc="lower center",
                columnspacing=1.5,
                handlelength=1.4,
                fontsize=9,
            )

    def lab(tool, m):
        return tool + "   " + m.upper()

    rows = [(t, m) for t in tools for m in modes]
    labs = [lab(*x) for x in rows]

    def order(table, co):
        return table[table.cohort == co].set_index(["classifier", "basecaller"]).loc[rows]

    # Acquisition and cohort flow
    f, ax = plt.subplots(figsize=(7, 5.25))
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def box(x, y, w, h, top, bot):
        ax.add_patch(
            Rectangle((x - w / 2, y - h / 2), w, h, facecolor="white", edgecolor=navy, lw=0.85)
        )
        if y == 50.5:
            for j, mode in enumerate(modes):
                ax.plot(
                    [x - 42 + 28 * j, x - 14 + 28 * j],
                    [y + 7] * 2,
                    color=palette[j],
                    lw=3,
                    solid_capstyle="butt",
                )
        if y == 7.5:
            ax.plot([x - w / 2, x + w / 2], [y + h / 2] * 2, color=orange if x < 50 else blue, lw=3)
        ax.text(x, y + 2.55, top, color=navy, ha="center", va="center", weight="bold", fontsize=10)
        ax.text(x, y - 2.65, bot, ha="center", va="center", fontsize=9)

    def arrow(x, a, b):
        ax.annotate(
            "",
            xy=(x, b),
            xytext=(x, a),
            arrowprops=dict(arrowstyle="-|>", lw=0.85, color=".22", shrinkA=0, shrinkB=1),
        )

    box(
        50,
        93,
        76,
        13,
        "119 patients, one specimen each",
        "64 surgical tissue specimens and 55 lumbar CSF specimens",
    )
    box(
        50,
        72,
        86,
        14,
        "Read starts during the first 90 minutes",
        "37,230,991 selected reads, including 54,198 that crossed the time boundary",
    )
    box(50, 50.5, 86, 14, "357 basecalled inputs", "FAST, HAC and SUP for each specimen")
    box(
        50,
        29,
        86,
        14,
        "1,071 classifier outputs",
        "nanoDx, Sturgeon and MethyLYZR applied to each input",
    )
    for x, y1, y2 in [
        (50, 86.5, 79),
        (50, 65, 57.5),
        (50, 43.5, 36),
        (25, 22, 14.5),
        (75, 22, 14.5),
    ]:
        arrow(x, y1, y2)
    box(25, 7.5, 47, 14, "Tissue  (n = 64)", "55 evaluable cases, 9 unresolved")
    box(75, 7.5, 47, 14, "Lumbar CSF  (n = 55)", "Descriptive analysis of class labels")
    save(f, 1)
    # Threshold crossing
    f, axes = plt.subplots(1, 2, figsize=(7.1, 3.8), sharey=True, gridspec_kw={"wspace": 0.23})
    for i, (co, ax) in enumerate(zip(cohorts, axes)):
        z = order(s1, co)
        for j, r in enumerate(z.itertuples()):
            ax.plot([r.pass_wilson95_low, r.pass_wilson95_high], [j, j], lw=1, c=".16")
            ax.plot(
                r.pass_pct,
                j,
                marker=["o", "s", "^"][j % 3],
                ms=6.4,
                color=palette[j % 3],
                mec="#333333",
                mew=0.45,
            )
            ax.text(103, j, str(r.pass_n), va="center", fontsize=8.5)
        ax.set(
            yticks=range(9),
            yticklabels=labs,
            xticks=range(0, 101, 20),
            xlim=(0, 100),
            ylim=(8.55, -0.55),
            xlabel="Above threshold (%)",
        )
        for y in (2.5, 5.5):
            ax.axhline(y, color=".75", lw=0.6)
        grid(ax)
        title(ax, ("A   Tissue  (n = 64)", "B   Lumbar CSF  (n = 55)")[i])
        ax.text(103, -0.8, "n", fontsize=8, style="italic")
    save(f, 2)
    # Tissue references
    f, ax = plt.subplots(figsize=(6.3, 4.2))
    z = s2.set_index(["classifier", "mode"]).loc[rows]
    stacked(
        ax,
        z[["concordant", "discordant", "below_with_reference"]].values,
        ["Family match", "Discordant", "Below threshold"],
        [green, red, gray],
        55,
        5,
    )
    ax.set(
        yticks=range(9),
        yticklabels=labs,
        xlabel="Tissue specimens with an evaluable family reference",
    )
    for j, r in enumerate(z.itertuples()):
        ax.text(
            57,
            j,
            f"{r.concordant}/{r.assessable_above}   ({r.concordance_pct:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax.text(57, -0.85, "Concordance", weight="bold", fontsize=8.5)
    save(f, 3)
    # Combined yield
    f, (left_ax, right_ax) = plt.subplots(
        1, 2, figsize=(7.05, 4.65), gridspec_kw={"width_ratios": [1.06, 1], "wspace": 0.78}
    )
    counts = []
    for mode in modes:
        part = patterns[patterns.basecaller == mode]
        matches = part[tools].eq("Concordant").sum(axis=1)
        counts.append([int(part.loc[matches.eq(n), "specimens"].sum()) for n in range(3, -1, -1)])
    stacked(
        left_ax,
        counts,
        ["3", "2", "1", "0"],
        ["#1B9E77", "#FDBF6F", "#A6CEE3", gray],
        55,
        10,
        False,
    )
    left_ax.set(yticks=range(3), yticklabels=["FAST", "HAC", "SUP"], xlabel="Tissue specimens")
    left_ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=4, handlelength=1, columnspacing=1
    )
    z = inc.set_index(["classifier", "basecaller"]).loc[rows]
    stacked(
        right_ax,
        z[["sole_match_others_below", "sole_match_with_discordance"]].values,
        ["Others below", "Conflict"],
        [green, red],
        4,
        1,
        False,
    )
    right_ax.set(yticks=range(9), yticklabels=labs, xlabel="Tissue specimens")
    right_ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        handlelength=1,
        columnspacing=1,
        fontsize=8.7,
    )
    for ax, txt in [
        (left_ax, "A   Number of matching tools"),
        (right_ax, "B   Only matching tool"),
    ]:
        ax.text(-0.16, 1.17, txt, weight="bold", transform=ax.transAxes, fontsize=10)
    save(f, 4)
    # Composition and features
    f, (left_ax, right_ax) = plt.subplots(
        1,
        2,
        figsize=(7.1, 4.5),
        sharey=True,
        gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.16},
    )
    z = order(s1, "CSF")
    stacked(
        left_ax,
        z[["control_above", "other_above", "below"]].values,
        ["Control", "Other", "Below"],
        ["#8FBBD9", "#E29A55", gray],
        55,
        10,
    )
    left_ax.set(yticks=range(9), yticklabels=labs, xlabel="CSF specimens")
    for j, (tool, m) in enumerate(rows):
        g = features[
            (features.cohort == "CSF")
            & (features.measurement == "features")
            & (features.basecaller == m)
            & (features.classifier == tool)
        ]
        for yes, sym, dy in [(True, "o", -0.14), (False, "s", 0.14)]:
            q = g[g.above_threshold == yes].iloc[0][["p25", "median", "p75"]].to_numpy(dtype=float)
            right_ax.plot([q[0], q[2]], [j + dy] * 2, color=".18", lw=1)
            right_ax.plot(
                q[1],
                j + dy,
                marker=sym,
                color=".1",
                ms=4.5,
                mfc=navy if yes else "#D9D9D9",
                label=("Above" if yes else "Below") if j == 0 else None,
            )
    right_ax.set_xscale("log")
    grid(right_ax)
    right_ax.set_xlabel("Retained features (log scale)")
    right_ax.legend(ncol=2, bbox_to_anchor=(0.5, 1.005), loc="lower center", fontsize=8.5)
    for ax, txt in [
        (left_ax, "A   CSF predictions"),
        (right_ax, "B   Features by threshold status"),
    ]:
        ax.text(0, 1.14, txt, weight="bold", transform=ax.transAxes, fontsize=10)
    save(f, 5)
    # Sensitivity and methylation
    f, axes = plt.subplots(
        3,
        2,
        figsize=(7, 8.65),
        gridspec_kw={"hspace": 0.78, "wspace": 0.48, "height_ratios": [1.45, 1.05, 1]},
    )
    pairs = [("fast", "hac"), ("fast", "sup"), ("hac", "sup")]
    brief = ["HAC vs FAST", "SUP vs FAST", "SUP vs HAC"]
    for i, co in enumerate(cohorts):
        ax = axes[0, i]
        y = 0
        ax.axvline(0, color=".55", lw=0.8)
        for j, tool in enumerate(tools):
            for k, (u, v) in enumerate(pairs):
                g = s5[
                    (s5.cohort == co)
                    & (s5.classifier == tool)
                    & (s5.hac_origin == "all")
                    & (s5["first"] == u)
                    & (s5.second == v)
                ].iloc[0]
                ax.plot(
                    [g.paired_conservative_exact95_low_pp, g.paired_conservative_exact95_high_pp],
                    [y, y],
                    lw=1,
                    c=".16",
                )
                ax.plot(
                    g.net_difference_pp,
                    y,
                    marker=["o", "s", "^"][k],
                    mfc=comp[k],
                    ms=5.25,
                    color="#333333",
                    mew=0.55,
                    label=brief[k] if j == 0 else None,
                )
                y += 1
            y += 0.5
        ax.set(
            xlim=(-35, 35),
            ylim=(9.6, -0.6),
            xticks=[-30, -15, 0, 15, 30],
            yticks=[1, 4.5, 8],
            yticklabels=tools,
            xlabel="Difference (percentage points)",
        )
        grid(ax)
        title(ax, ("A   Tissue", "B   Lumbar CSF")[i])
        ax = axes[1, i]
        for j, source in enumerate(tools + ["MethyLYZR read and probe"]):
            for k, (u, v) in enumerate(pairs):
                g = s7[
                    (s7.cohort == co)
                    & (s7.source == source)
                    & (s7["first"] == u)
                    & (s7.second == v)
                ].iloc[0]
                ax.plot(
                    g.median_binary_agreement * 100,
                    j + (k - 1) * 0.19,
                    marker=["o", "s", "^"][k],
                    mfc=comp[k],
                    ms=5.25,
                    color="#333333",
                    mew=0.55,
                )
        ax.set(
            yticks=range(4),
            yticklabels=tools + ["Read + probe"],
            ylim=(3.5, -0.5),
            xlim=(97, 100),
            xticks=range(97, 101),
            xlabel="Median agreement (%)",
        )
        grid(ax)
        title(ax, ("C   Shared measurements", "D   Shared measurements")[i])
        ax = axes[2, i]
        for j, m in enumerate(modes):
            g = agg[
                (agg.cohort == co) & (agg.basecaller == m) & (agg.confidence == 0.8)
            ].sort_values("min_q")
            ax.plot(
                g.min_q,
                g.above,
                ls=["-", "--", ":"][j],
                marker=["o", "s", "^"][j],
                mfc=palette[j],
                ms=5.4,
                color=palette[j],
                mec="#333333",
                mew=0.45,
                lw=1.6,
                label=m.upper(),
            )
        ax.set(
            xticks=[7, 9, 10, 12],
            ylim=(29, 50),
            yticks=range(30, 51, 5),
            xlabel="Minimum read quality",
            ylabel="Above threshold (n)",
        )
        ax.grid(axis="y", color=".86", lw=0.5)
        title(ax, ("E   MethyLYZR in tissue", "F   MethyLYZR in CSF")[i])
    f.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.977),
        ncol=3,
        fontsize=9,
    )
    f.legend(
        *axes[2, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.51, 0.001),
        ncol=3,
        fontsize=9,
    )
    save(f, 6)
    mpl.rcParams["text.color"] = "black"

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(7.1, 8.35),
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.23, "wspace": 0.17},
    )
    colors = ["#8FBBD9", "#E29A55", "#E6E6E6"]
    for i, tool in enumerate(tools):
        for j, mode in enumerate(modes):
            ax = axes[i, j]
            sub = by[(by.classifier == tool) & (by.basecaller == mode)]
            if len(sub) != 5:
                raise ValueError("Expected five fraction groups per classifier and mode")
            for y, r in enumerate(sub.itertuples()):
                left = 0
                for c, n in zip(colors, [r.control, r.other, r.below]):
                    width = 100 * n / r.n
                    ax.barh(
                        y, width, left=left, color=c, edgecolor="white", height=0.72, linewidth=0.55
                    )
                    if n:
                        ax.text(left + width / 2, y, str(n), ha="center", va="center", size=8.5)
                    left += width
                if not np.isclose(left, 100):
                    raise ValueError("Inconsistent group counts")
            ax.set(
                ylim=(4.55, -0.55),
                xlim=(0, 100),
                yticks=range(5),
                yticklabels=[
                    "<5%  (25)",
                    "5 to <10%  (8)",
                    "10 to <25%  (9)",
                    "25 to 100%  (8)",
                    "Missing  (5)",
                ],
                xticks=[0, 50, 100],
            )
            if i == 0:
                ax.set_title(mode.upper(), pad=10)
            if j == 0:
                ax.set_ylabel(tool, weight="bold", labelpad=9, size=10)
            if i < 2:
                ax.tick_params(axis="x", length=0)
    fig.legend(
        handles=[
            Patch(facecolor=c, label=legend_label)
            for c, legend_label in zip(colors, ["Control", "Other label", "Below threshold"])
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.987),
        ncol=3,
    )
    fig.text(
        0.51,
        0.045,
        "Proportion of CSF specimens within each historical fraction group (%)",
        ha="center",
        fontsize=9,
    )
    save(fig, "S1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.workbook, args.output)
