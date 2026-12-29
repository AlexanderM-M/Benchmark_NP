"""Matched 90-minute CNS methylation analysis from coded classifier exports."""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

BASECALLS = ["fast", "hac", "sup"]
CLASSIFIERS = ["nanoDx", "Sturgeon", "MethyLYZR"]
THRESHOLDS = dict(nanoDx=0.2, Sturgeon=0.8, MethyLYZR=0.6)
KEY = ["sample_id", "cohort", "basecaller"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def classify(calls, tax):
    """Require exact taxonomy matches, even for below-threshold predictions."""
    key = ["classifier", "prediction_level", "prediction_class_id", "prediction_raw"]
    mc = tax.loc[tax.diagnostic_level.eq("MC")].rename(
        columns={
            "diagnostic_level": "prediction_level",
            "class_id": "prediction_class_id",
            "class_label_raw": "prediction_raw",
            "analysis_family": "prediction_family",
        }
    )
    out = calls.merge(mc[key + ["prediction_family"]], on=key, how="left", validate="m:1")
    require(
        out.prediction_family.notna().all() and out.prediction_family.ne("").all(),
        "Unmapped prediction",
    )
    require(
        out.score.between(0, 1).all() and out.classifier.isin(CLASSIFIERS).all(),
        "Unexpected score or classifier",
    )
    out["above_threshold"] = out.score.ge(out.classifier.map(THRESHOLDS))
    out["control_label"] = out.prediction_family.eq("control_reactive_inflammatory")
    return out


def load(folder):
    calls = pd.read_csv(folder / "predictions.csv", dtype={"prediction_class_id": str})
    gpu = pd.read_csv(folder / "acquisition.csv")
    ref = pd.read_csv(folder / "reference.csv").rename(
        columns={"reference_family": "proposed_family"}
    )
    tax = pd.read_csv(folder / "mapping.csv", dtype={"class_id": str}, keep_default_na=False)[
        ["classifier", "diagnostic_level", "class_id", "class_label_raw", "analysis_family"]
    ]
    require(
        len(calls) == 1071 and calls.window_minutes.eq(90).all(),
        "Expected 1,071 matched predictions",
    )
    require(
        calls[KEY].notna().all().all() and not calls.duplicated(KEY + ["classifier"]).any(),
        "Check specimen keys",
    )
    require(calls.basecaller.isin(BASECALLS).all(), "Unknown mode")
    roster = calls[KEY[:2]].drop_duplicates()
    require(
        roster.sample_id.is_unique
        and roster.cohort.value_counts().to_dict() == {"Tissue": 64, "CSF": 55},
        "Check cohort membership",
    )
    require(len(gpu) == 357 and len(ref) == 119, "Incomplete metadata")
    d = classify(calls, tax).merge(ref, on="sample_id", validate="m:1")
    require(
        len(d) == len(calls)
        and len(d[KEY].drop_duplicates().merge(gpu, on=KEY, validate="1:1")) == 357,
        "Inconsistent keys",
    )
    require(d.loc[d.cohort == "CSF", "proposed_family"].isna().all(), "No tissue reference for CSF")
    d["hac_origin"] = d.sample_id.map(
        gpu[gpu.basecaller == "hac"].set_index("sample_id").reused_or_generated
    )
    require(d.hac_origin.isin(["generated", "reused"]).all(), "Invalid HAC origin")
    return d, gpu, tax


def wilson(k, n):
    if not n:
        return np.nan, np.nan
    z = 1.959963984540054
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (center - radius), 100 * (center + radius)


def rate(k, n, prefix):
    low, high = wilson(k, n)
    return {
        f"{prefix}_n": k,
        f"{prefix}_denominator": n,
        f"{prefix}_pct": 100 * k / n if n else np.nan,
        f"{prefix}_wilson95_low": low,
        f"{prefix}_wilson95_high": high,
    }


def paired_basecaller_tables(calls):
    rows = []
    for keys, group in calls.groupby(["cohort", "classifier"]):
        for first, second in itertools.combinations(BASECALLS, 2):
            a = group[group.basecall.eq(first)].set_index("sample_id")
            b = group[group.basecall.eq(second)].set_index("sample_id").reindex(a.index)
            aa, bb = a, b
            gain = int((~aa.above_threshold & bb.above_threshold).sum())
            loss = int((aa.above_threshold & ~bb.above_threshold).sum())
            n = len(aa)
            # Simultaneous 97.5% exact binomial intervals for the two discordant
            # probabilities imply >=95% coverage for their difference by the
            # union bound. Conservative, but nondegenerate with zero switches.
            if n:
                gci = binomtest(gain, n).proportion_ci(confidence_level=0.975, method="exact")
                lci = binomtest(loss, n).proportion_ci(confidence_level=0.975, method="exact")
                low, high = 100 * (gci.low - lci.high), 100 * (gci.high - lci.low)
            else:
                low, high = np.nan, np.nan
            both = aa.above_threshold & bb.above_threshold
            identical = aa.loc[both, "prediction_raw"].eq(bb.loc[both, "prediction_raw"])
            rows.append(
                {
                    "cohort": keys[0],
                    "classifier": keys[1],
                    "first": first,
                    "second": second,
                    "complete_score_pairs_n": n,
                    "missing_or_invalid_pairs_n": len(a) - n,
                    "gained_threshold_n": gain,
                    "lost_threshold_n": loss,
                    "net_difference_pp": 100 * (gain - loss) / n if n else np.nan,
                    "paired_conservative_exact95_low_pp": low,
                    "paired_conservative_exact95_high_pp": high,
                    "mcnemar_exact_p": binomtest(gain, gain + loss, 0.5).pvalue
                    if gain + loss
                    else 1.0,
                    "both_reportable_n": int(both.sum()),
                    "same_normalized_label_n": int(identical.sum()),
                    "score_spearman_rho": spearmanr(aa.score, bb.score).statistic
                    if n > 2
                    else np.nan,
                    "interpretation": "exploratory_paired_comparison_not_equivalence",
                }
            )
    return pd.DataFrame(rows)


def summaries(calls, gpu):
    endpoints, technical, coverage, patterns, exclusive = [], [], [], [], []
    for (cohort, mode), group in calls.groupby(["cohort", "basecaller"], sort=False):
        base = dict(cohort=cohort, basecaller=mode)
        sets = group.pivot(index="sample_id", columns="classifier", values="above_threshold")[
            CLASSIFIERS
        ]
        size = sets.sum(axis=1)
        n = len(size)
        coverage.append(
            dict(
                **base,
                **rate(int(size.gt(0).sum()), n, "any"),
                none=int((size == 0).sum()),
                one=int((size == 1).sum()),
                two=int((size == 2).sum()),
                three=int((size == 3).sum()),
            )
        )
        for flags in itertools.product([False, True], repeat=3):
            patterns.append(
                dict(
                    **base,
                    **dict(zip(CLASSIFIERS, flags)),
                    specimens=int(sets.eq(list(flags)).all(axis=1).sum()),
                )
            )
        for c in CLASSIFIERS:
            t = group[group.classifier == c]
            passed = t[t.above_threshold]
            ctr = int(passed.control_label.sum())
            key = dict(**base, classifier=c)
            endpoints.append(
                dict(
                    **key,
                    **rate(len(passed), n, "pass"),
                    below=n - len(passed),
                    control_above=ctr,
                    other_above=len(passed) - ctr,
                )
            )
            alone = sets[c] & size.eq(1)
            exclusive.append(
                dict(
                    **key,
                    exclusive_above=int(alone.sum()),
                    exclusive_control=int(
                        passed[passed.sample_id.isin(sets.index[alone])].control_label.sum()
                    ),
                    any_other=int(sets.drop(columns=c).any(axis=1).sum()),
                    n=n,
                )
            )
            row = dict(**key, n=n, assembly=t.assembly.iloc[0], tool=t.tool.iloc[0])
            for field in [
                "features",
                "wall_seconds",
                "threshold_C",
                "site_rows",
                "valid_coverage",
                "fail",
                "probe_calls",
                "after_Q_calls",
                "used_calls",
            ]:
                v = t[field].dropna()
                if len(v):
                    for suffix, q in [("p25", 0.25), ("median", 0.5), ("p75", 0.75)]:
                        row[field + "_" + suffix] = v.quantile(q)
            technical.append(row)
    paired, subgroups = [], []
    for origin in ["all", "generated", "reused"]:
        d = calls if origin == "all" else calls[calls.hac_origin == origin]
        p = paired_basecaller_tables(d.rename(columns={"basecaller": "basecall"}))
        p.insert(0, "hac_origin", origin)
        paired.append(p)
        for (cohort, mode, c), rows in d.groupby(["cohort", "basecaller", "classifier"]):
            subgroups.append(
                dict(
                    hac_origin=origin,
                    cohort=cohort,
                    basecaller=mode,
                    classifier=c,
                    **rate(int(rows.above_threshold.sum()), len(rows), "pass"),
                )
            )
    paired = pd.concat(paired, ignore_index=True)
    paired["holm_p_within_18"] = np.nan
    primary = paired[paired.hac_origin == "all"].mcnemar_exact_p.sort_values()
    paired.loc[primary.index, "holm_p_within_18"] = (
        (primary * np.arange(len(primary), 0, -1)).cummax().clip(upper=1)
    )
    # Post hoc influence check. Select on missing parents without consulting scores.
    csf_hac = gpu[(gpu.cohort == "CSF") & (gpu.basecaller == "hac")]
    extreme = csf_hac.nlargest(1, "missing_raw_parents_n").iloc[0]
    reduced = calls[(calls.cohort == "CSF") & (calls.sample_id != extreme.sample_id)]
    influence = paired_basecaller_tables(reduced.rename(columns={"basecaller": "basecall"}))
    influence["omitted_missing_parents"] = int(extreme.missing_raw_parents_n)
    influence["omitted_selected_parents"] = int(extreme.selected_raw_reads_n)
    influence = influence.merge(
        paired[paired.hac_origin == "all"][
            [
                "cohort",
                "classifier",
                "first",
                "second",
                "net_difference_pp",
                "gained_threshold_n",
                "lost_threshold_n",
            ]
        ],
        on=["cohort", "classifier", "first", "second"],
        validate="one_to_one",
        suffixes=("", "_full"),
    )
    retention = []
    for (cohort, mode), t in gpu.groupby(["cohort", "basecaller"]):
        selected, missing = int(t.selected_raw_reads_n.sum()), int(t.missing_raw_parents_n.sum())
        retention.append(
            dict(
                cohort=cohort,
                basecaller=mode,
                specimens=len(t),
                selected_parents=selected,
                missing_parents=missing,
                missing_pct=100 * missing / selected,
                median_specimen_missing_pct=(
                    100 * t.missing_raw_parents_n / t.selected_raw_reads_n
                ).median(),
                boundary_crossing=int(t.boundary_crossing.sum()),
                reused=int(t.reused_or_generated.eq("reused").sum()),
                unresolved_modification_model=int(t.modification_model_id.eq("UNRESOLVED").sum()),
            )
        )
    models = (
        gpu.groupby(
            [
                "cohort",
                "basecaller",
                "reused_or_generated",
                "basecall_model_id",
                "modification_model_id",
            ]
        )
        .size()
        .reset_index(name="inputs")
    )
    tables = dict(
        endpoints=pd.DataFrame(endpoints),
        coverage=pd.DataFrame(coverage),
        exclusive=pd.DataFrame(exclusive),
        overlap=pd.DataFrame(patterns),
        paired=paired,
        hac_subgroups=pd.DataFrame(subgroups),
        retention=pd.DataFrame(retention),
        influence=influence,
        models=models,
        technical=pd.DataFrame(technical),
    )
    for k, t in tables.items():
        tables[k] = t.sort_values("cohort", ascending=False, kind="stable").reset_index(drop=True)
    return tables


def tissue(d, tax):
    rows = d[d.cohort == "Tissue"].copy()
    mc = tax[tax.diagnostic_level == "MC"].rename(columns={"analysis_family": "proposed_family"})
    rows["assessable"] = rows.proposed_family.notna()
    rows["pass_cutoff"] = rows.above_threshold
    represented = mc.groupby("classifier").proposed_family.agg(set).to_dict()
    rows["family_in_model"] = [
        r.proposed_family in represented[r.classifier] for r in rows.itertuples()
    ]
    rows["concordant"] = (
        rows.assessable & rows.pass_cutoff & rows.prediction_family.eq(rows.proposed_family)
    )
    rows["discordant"] = rows.assessable & rows.pass_cutoff & ~rows.concordant
    rows["outcome"] = np.select(
        [~rows.assessable, ~rows.pass_cutoff, rows.concordant],
        ["Unresolved reference", "Below threshold", "Concordant"],
        default="Discordant",
    )
    summary = []
    for mode in BASECALLS:
        for tool in CLASSIFIERS:
            z = rows[(rows.basecaller == mode) & (rows.classifier == tool)]
            n = int(z.assessable.sum())
            both = z[z.pass_cutoff & z.assessable]
            hits = int(z.concordant.sum())
            covered = z[z.family_in_model & z.pass_cutoff]
            require(
                len(z) == 64 and hits + int(z.discordant.sum()) == len(both),
                "Endpoint denominators",
            )
            summary.append(
                dict(
                    mode=mode,
                    classifier=tool,
                    tissue=len(z),
                    above_threshold=int(z.pass_cutoff.sum()),
                    evaluable_references=n,
                    unresolved_references=len(z) - n,
                    assessable_above=len(both),
                    concordant=hits,
                    discordant=int(z.discordant.sum()),
                    below_with_reference=n - len(both),
                    concordance_pct=100 * hits / len(both) if len(both) else None,
                    concordant_yield_pct=100 * hits / n if n else None,
                    reference_outside_model=int((z.assessable & ~z.family_in_model).sum()),
                    above_with_represented_reference=len(covered),
                    concordance_represented_pct=100 * hits / len(covered) if len(covered) else None,
                )
            )
    case = []
    for (sid, mode), g in rows.groupby(["sample_id", "basecaller"]):
        passing = g[g.pass_cutoff]
        case.append(
            dict(
                sample_id=sid,
                basecaller=mode,
                assessable=g.assessable.all(),
                conflict=passing.prediction_family.nunique() > 1,
                at_least_one_match=g.concordant.any(),
                at_least_one_mismatch=g.discordant.any(),
                mixed=g.concordant.any() and g.discordant.any(),
            )
        )
    overlap = pd.DataFrame(case).groupby("basecaller").sum(numeric_only=True).reset_index()
    return rows, pd.DataFrame(summary), overlap


def technical(a, b):
    """Summarize paired shared measurements and retained probe counts."""
    require(len(a) == 1428 and len(b) == 2142, "Incomplete secondary analyses")
    z = (
        a.groupby(["cohort", "source", "first", "second"])
        .agg(
            specimens=("sample_id", "size"),
            with_overlap=("shared", lambda v: (v > 0).sum()),
            median_shared=("shared", "median"),
            median_jaccard=("overlap_fraction", "median"),
            median_abs_difference=("mean_abs_difference", "median"),
            median_signed_difference=("bias_second_minus_first", "median"),
            median_binary_agreement=("binary_agreement", "median"),
            median_pearson=("pearson", "median"),
            calculable_correlations=("pearson", "count"),
        )
        .reset_index()
    )
    b["retained_pct"] = 100 * b.retained_hits / b.available_hits
    f = (
        b.groupby(["cohort", "basecaller", "min_q", "confidence"])
        .agg(
            specimens=("sample_id", "size"),
            median_hits=("retained_hits", "median"),
            median_reads=("reads", "median"),
            median_probes=("probes", "median"),
            median_retained_pct=("retained_pct", "median"),
            zero_probes=("probes", lambda v: int((v == 0).sum())),
            median_methylated_fraction=("methylated_fraction", "median"),
        )
        .reset_index()
    )
    return z, f


def filtering(d, tax, b):
    lookup = (
        tax[(tax.classifier == "MethyLYZR") & (tax.diagnostic_level == "MC")]
        .set_index("class_label_raw")
        .analysis_family
    )
    require(not b.duplicated(KEY + ["min_q", "confidence"]).any(), "Duplicate filter setting")
    settings = {(7, 0.8), (9, 0.8), (10, 0.8), (12, 0.8), (9, 0.7), (9, 0.9)}
    require(
        set(zip(b.min_q, b.confidence)) == settings and b.groupby(KEY).size().eq(6).all(),
        "Incomplete filter grid",
    )
    e = b.merge(d[d.classifier == "MethyLYZR"], on=KEY, validate="m:1", suffixes=("", "_original"))
    require(
        len(e) == len(b) and e.top.isna().eq(e.retained_hits.eq(0)).all(), "Check filter inputs"
    )
    baseline = e[(e.min_q == 9) & (e.confidence == 0.8)]
    require(
        baseline.top.eq(baseline.prediction_raw).all()
        and np.allclose(baseline.score, baseline.score_original, rtol=0, atol=1e-6),
        "Baseline rerun mismatch",
    )
    e["above"] = e.score.ge(THRESHOLDS["MethyLYZR"])
    family = e.top.map(lookup)
    require(
        family.isna().eq(e.top.isna()).all() and e.top.isna().eq(e.score.isna()).all(),
        "Unmapped filter result",
    )
    e["match"] = e.above & family.eq(e.proposed_family)
    e["changed"] = e.top.notna() & e.top.ne(e.prediction_raw)
    e["with_ref"] = e.proposed_family.notna()
    e["gain"] = e.above & ~e.above_threshold
    e["loss"] = ~e.above & e.above_threshold
    e["new_match"] = e.match & ~e.outcome.eq("Concordant")
    e["lost_match"] = ~e.match & e.outcome.eq("Concordant")
    e["no_score"] = e.retained_hits.eq(0)
    e["both_above"] = e.above & e.above_threshold
    e["switch_above"] = e.changed & e.both_above
    e["above_with_ref"] = e.above & e.with_ref
    agg = (
        e.groupby(["cohort", "basecaller", "min_q", "confidence"])
        .agg(
            n=("sample_id", "size"),
            no_score=("no_score", "sum"),
            above=("above", "sum"),
            gain=("gain", "sum"),
            loss=("loss", "sum"),
            changed_top=("changed", "sum"),
            both_above=("both_above", "sum"),
            changed_top_both_above=("switch_above", "sum"),
            with_reference=("with_ref", "sum"),
            above_with_reference=("above_with_ref", "sum"),
            matching=("match", "sum"),
            gained_match=("new_match", "sum"),
            lost_match=("lost_match", "sum"),
        )
        .reset_index()
    )
    agg.loc[agg.cohort == "CSF", agg.columns[-5:]] = np.nan
    return agg


def contributions(t):
    add = []
    mix = []
    for mode in BASECALLS:
        z = t[t.basecaller == mode].pivot(
            index="sample_id", columns="classifier", values="outcome"
        )[CLASSIFIERS]
        hit = z.eq("Concordant")
        miss = z.eq("Discordant")
        for tool in CLASSIFIERS:
            others = hit.drop(columns=tool).any(axis=1)
            sole = hit[tool] & ~others
            add.append(
                [
                    mode,
                    tool,
                    len(z),
                    hit[tool].sum(),
                    others.sum(),
                    hit.any(axis=1).sum(),
                    sole.sum(),
                    (sole & ~miss.any(axis=1)).sum(),
                    (sole & miss.any(axis=1)).sum(),
                    (miss[tool] & others).sum(),
                ]
            )
        for vals, n in z.value_counts().items():
            mix.append([mode, *vals, n])
    inc = pd.DataFrame(
        add,
        columns=[
            "basecaller",
            "classifier",
            "evaluable",
            "matching",
            "match_without_tool",
            "match_any_tool",
            "sole_match",
            "sole_match_others_below",
            "sole_match_with_discordance",
            "discordant_despite_other_match",
        ],
    )
    pat = pd.DataFrame(mix, columns=["basecaller", *CLASSIFIERS, "specimens"])
    return inc, pat


def strata(d):
    tech = []
    for (co, mode, tool), g in d.groupby(["cohort", "basecaller", "classifier"]):
        for x in ["aligned_primary", "features", "median_length"]:
            for state, j in g.groupby("above_threshold"):
                tech.append([co, mode, tool, x, state, len(j), *j[x].quantile([0.25, 0.5, 0.75])])
    tech = pd.DataFrame(
        tech,
        columns=[
            "cohort",
            "basecaller",
            "classifier",
            "measurement",
            "above_threshold",
            "n",
            "p25",
            "median",
            "p75",
        ],
    )
    cs = d.query('cohort=="CSF"')
    fra = cs.query('classifier=="nanoDx"').pivot(
        index="sample_id", columns="basecaller", values="tumour_fraction_percent"
    )
    require(fra.stack().dropna().between(0, 100).all(), "Invalid fraction")
    frac = []
    for mode in BASECALLS:
        for tool in CLASSIFIERS:
            g = cs[(cs.basecaller == mode) & (cs.classifier == tool)].copy()
            for fmode in BASECALLS:
                x = g.sample_id.map(fra[fmode])
                valid = x.notna()
                frac.append(
                    [
                        mode,
                        tool,
                        fmode,
                        len(g),
                        valid.sum(),
                        (~valid).sum(),
                        x.median(),
                        spearmanr(x[valid], g.score[valid]).statistic,
                        *[
                            val
                            for sel in [
                                ~g.above_threshold,
                                g.above_threshold & g.control_label,
                                g.above_threshold & ~g.control_label,
                            ]
                            for val in [(sel & valid).sum(), x[sel].median()]
                        ],
                    ]
                )
    fr = pd.DataFrame(
        frac,
        columns=[
            "basecaller",
            "classifier",
            "historical_estimate_mode",
            "total",
            "available",
            "missing",
            "median_recorded_pct",
            "rho_score_vs_recorded_pct",
            "below_n",
            "below_median_pct",
            "control_n",
            "control_median_pct",
            "other_n",
            "other_median_pct",
        ],
    )

    return tech, fr


def additional(d):
    cs = d[d.cohort == "CSF"]
    fra = cs[cs.classifier == "nanoDx"].pivot(
        index="sample_id", columns="basecaller", values="tumour_fraction_percent"
    )
    control = cs.copy()
    control["bin"] = (
        pd.cut(
            control.sample_id.map(fra.hac),
            [0, 5, 10, 25, 101],
            right=False,
            labels=["<5%", "5 to <10%", "10 to <25%", "25 to 100%"],
        )
        .astype("string")
        .fillna("Missing")
    )
    control["ctrl"] = control.above_threshold & control.control_label
    control["other"] = control.above_threshold & ~control.control_label
    by = (
        control.groupby(["basecaller", "classifier", "bin"])
        .agg(
            n=("sample_id", "size"),
            above=("above_threshold", "sum"),
            control=("ctrl", "sum"),
            other=("other", "sum"),
            median_features=("features", "median"),
        )
        .reset_index()
    )
    by["below"] = by.n - by.above
    for col in ["above", "control", "other"]:
        by[col + "_pct"] = 100 * by[col] / by.n
        by[[col + "_low95", col + "_high95"]] = [wilson(x, n) for x, n in zip(by[col], by.n)]
    by["bin"] = pd.Categorical(
        by.bin, ["<5%", "5 to <10%", "10 to <25%", "25 to 100%", "Missing"], ordered=True
    )
    by = by.sort_values(["basecaller", "classifier", "bin"])
    qc = d[d.classifier.isin(["Sturgeon", "nanoDx"])].copy()
    qc["fail_pct"] = 100 * qc.fail / (qc.fail + qc.valid_coverage)
    filts = (
        qc.groupby(["cohort", "classifier", "basecaller"])
        .agg(
            n=("sample_id", "size"),
            threshold_min=("threshold_C", "min"),
            threshold_median=("threshold_C", "median"),
            threshold_max=("threshold_C", "max"),
            fail_pct_q1=("fail_pct", lambda a: a.quantile(0.25)),
            fail_pct_median=("fail_pct", "median"),
            fail_pct_q3=("fail_pct", lambda a: a.quantile(0.75)),
        )
        .reset_index()
    )
    g = d[d.cohort == "Tissue"].copy()
    g["only"] = g.above_threshold & g.groupby(
        ["sample_id", "basecaller"]
    ).above_threshold.transform("sum").eq(1)
    g["only_match"] = g["only"] & g.outcome.eq("Concordant")
    g["only_wrong"] = g["only"] & g.outcome.eq("Discordant")
    g["only_unknown"] = g["only"] & g.outcome.eq("Unresolved reference")
    exclusive = (
        g.groupby(["basecaller", "classifier"])
        .agg(
            exclusive=("only", "sum"),
            concordant=("only_match", "sum"),
            discordant=("only_wrong", "sum"),
            unresolved=("only_unknown", "sum"),
        )
        .reset_index()
    )
    return by, filts, exclusive


def analyze(folder):
    d, gpu, tax = load(folder)
    tables = summaries(d, gpu)
    tissue_rows, s2, s3 = tissue(d, tax)
    for col, n in [("concordance", "assessable_above"), ("yield", "evaluable_references")]:
        s2[[col + "_low95_pct", col + "_high95_pct"]] = [
            wilson(k, count) for k, count in zip(s2.concordant, s2[n])
        ]
    resolved = tissue_rows[tissue_rows.assessable]
    s12, s13 = contributions(resolved)
    s21 = (
        resolved.groupby(["proposed_family", "classifier", "basecaller"])
        .agg(
            specimens=("sample_id", "size"),
            above=("above_threshold", "sum"),
            matched=("concordant", "sum"),
            discordant=("discordant", "sum"),
        )
        .reset_index()
        .rename(columns={"proposed_family": "reference_family"})
    )
    b = pd.read_csv(folder / "filters.csv")
    a = pd.read_csv(folder / "measurements.csv")
    require(
        not a.duplicated(["sample_id", "cohort", "source", "first", "second"]).any(),
        "Duplicate measurement pairs",
    )
    require(
        len(a.merge(d[KEY[:2]].drop_duplicates(), on=KEY[:2], validate="m:1")) == len(a),
        "Unknown measurement specimen",
    )
    require(a.groupby(KEY[:2]).size().eq(12).all(), "Expected twelve paired summaries per specimen")
    s7, s8 = technical(a, b)
    d = d.merge(
        tissue_rows[KEY + ["classifier", "outcome"]],
        on=KEY + ["classifier"],
        how="left",
        validate="1:1",
    )
    s14 = filtering(d, tax, b)
    metadata = b[KEY + ["median_length", "tumour_fraction_percent"]].drop_duplicates()
    d = d.merge(metadata, on=KEY, validate="m:1")
    s15, s16 = strata(d)
    s22, s23, s24 = additional(d)
    return [
        tables["endpoints"],
        s2,
        s3,
        tables["coverage"],
        tables["paired"],
        tables["retention"],
        s7,
        s8,
        tables["technical"],
        tables["exclusive"],
        tables["overlap"],
        s12,
        s13,
        s14,
        s15,
        s16,
        tax,
        tables["hac_subgroups"],
        tables["influence"],
        tables["models"],
        s21,
        s22,
        s23,
        s24,
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    tables = analyze(args.inputs)
    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        for i, t in enumerate(tables, 1):
            t.to_excel(writer, sheet_name=f"S{i}", index=False)
