"""Synthetic checks of the paper's main endpoint definitions."""

import unittest
import pandas as pd
from analysis import (
    classify,
    contributions,
    paired_basecaller_tables,
    CLASSIFIERS,
    BASECALLS,
    wilson,
)


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.mapping = pd.DataFrame(
            [
                {
                    "classifier": "nanoDx",
                    "diagnostic_level": "MC",
                    "class_id": "control",
                    "class_label_raw": "CONTR, HEMI",
                    "analysis_family": "control_reactive_inflammatory",
                }
            ]
        )
        self.calls = pd.DataFrame(
            [
                {
                    "classifier": "nanoDx",
                    "prediction_level": "MC",
                    "prediction_class_id": "control",
                    "prediction_raw": "CONTR, HEMI",
                    "score": score,
                }
                for score in [0.2, 0.19999]
            ]
        )

    def test_control_class_and_exact_cutoff(self):
        z = classify(self.calls, self.mapping)
        self.assertEqual(z.above_threshold.tolist(), [True, False])
        self.assertTrue(z.control_label.all())

    def test_unknown_class_is_an_error(self):
        self.calls.loc[0, "prediction_raw"] = "HEMI"
        with self.assertRaisesRegex(ValueError, "Unmapped"):
            classify(self.calls, self.mapping)

    def test_sole_match_may_coexist_with_disagreement(self):
        data = pd.DataFrame(
            [
                (mode, tool, case, status)
                for mode in BASECALLS
                for case, statuses in enumerate(
                    [
                        ["Concordant", "Below threshold", "Below threshold"],
                        ["Concordant", "Discordant", "Below threshold"],
                    ]
                )
                for tool, status in zip(CLASSIFIERS, statuses)
            ],
            columns=["basecaller", "classifier", "sample_id", "outcome"],
        )
        totals, _ = contributions(data)
        first = totals[totals.classifier == "nanoDx"]
        self.assertTrue(first.sole_match.eq(2).all())
        self.assertTrue(first.sole_match_with_discordance.eq(1).all())

    def test_paired_gains_and_losses(self):
        data = pd.DataFrame(
            [
                ("Tissue", "Sturgeon", mode, case, "test", score, score >= 0.8)
                for mode, scores in zip(
                    BASECALLS, [[0.9, 0.7, 0.5], [0.5, 0.9, 0.8], [0.9, 0.7, 0.5]]
                )
                for case, score in enumerate(scores)
            ],
            columns=[
                "cohort",
                "classifier",
                "basecall",
                "sample_id",
                "prediction_raw",
                "score",
                "above_threshold",
            ],
        )
        paired = paired_basecaller_tables(data.sample(frac=1, random_state=1))
        row = paired[(paired["first"] == "fast") & (paired.second == "hac")].iloc[0]
        self.assertEqual((row.gained_threshold_n, row.lost_threshold_n), (2, 1))
        self.assertAlmostEqual(row.net_difference_pp, 100 / 3)
        self.assertEqual(
            paired[paired["first"].eq("fast") & paired.second.eq("sup")].mcnemar_exact_p.item(), 1
        )

    def test_wilson_endpoints(self):
        self.assertAlmostEqual(wilson(0, 10)[0], 0)
        self.assertAlmostEqual(wilson(10, 10)[1], 100)
