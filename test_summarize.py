import csv
import io
import unittest
from statistics import mean
from unittest.mock import Mock

import summarize as s


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = s.RESULTS / "baseline" / "metrics.csv"
        cls.baseline = s.read_metrics(cls.path)
        cls.adaptive = s.read_metrics(s.RESULTS / "adaptive" / "metrics.csv")
        cls.comparison, cls.paired = s.tables(cls.baseline, cls.adaptive)

    def test_reproduce_tables(self):
        for name, rows, count in (("comparison.csv", self.comparison, 20),
                                  ("paired.csv", self.paired, 52)):
            self.assertEqual(len(rows), count)
            self.assertEqual(s.csv_text(rows), (s.RESULTS / name).read_text(encoding="utf-8"))

    def test_paired_r1(self):
        hits = {angle: [x["net_hits"] for x in self.paired
                        if x["metric"] == "R@1" and x["fov"] == angle] for angle in s.SEEDS}
        self.assertEqual(hits, {0: [8], 360: [-51, -37, -33], 180: [-97, -52, -138],
                                90: [84, 57, 86], 70: [145, 152, 126]})
        r1 = {x["fov"]: x for x in self.comparison if x["metric"] == "R@1"}
        self.assertIsNone(r1[0]["adaptive_eval_std"])
        self.assertAlmostEqual(r1[70]["baseline_eval_std"], 0.621168, places=6)
        self.assertAlmostEqual(mean(r1[k]["adaptive_minus_baseline_pp"] for k in (360,180,90,70)),
                               0.227, places=6)
        self.assertIn("38.6%", s.summary(self.comparison, self.paired))

    def test_keyed_pairing_and_input_checks(self):
        header, *rows = self.path.read_text(encoding="utf-8").splitlines()

        def parse(records):
            path = Mock()
            path.open.return_value = io.StringIO("\n".join([header, *records]))
            return s.read_metrics(path)

        self.assertEqual(parse(rows[::-1]), self.baseline)
        for records in (rows[:-1], rows + [rows[0]], [rows[0].replace("0,42,", "0,99,")] + rows[1:]):
            with self.assertRaises(ValueError):
                parse(records)
        for value in ("nan", "101", "25.123456", "100", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse([rows[0].replace("96.533093", value)] + rows[1:])

    def test_training_logs(self):
        for run in ("baseline", "adaptive"):
            with (s.RESULTS / run / "epoch_metrics.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["epoch"]) for r in rows], list(range(1, 81)))
            self.assertEqual([int(r["epoch"]) for r in rows if r["val_180_r1"]], list(range(4, 81, 4)))
        info = s.curriculum_summary(s.RESULTS / "adaptive" / "curriculum.csv")
        self.assertIn("181.28 / 180.22 / 180.21", info)
        self.assertIn("198.51", info)
        self.assertIn("mean 1.08, maximum 2.81 at epoch 8", info)


if __name__ == "__main__":
    unittest.main()
