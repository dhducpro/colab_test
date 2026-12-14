"""Run with python -B -m unittest test_report."""

import csv
import tempfile
from pathlib import Path
from statistics import stdev
import unittest

from report import export


def sample(name="a", n=53, seq=(100, 100, 100, 100, 100), integ=(80, 80, 80, 80, 80)):
    rows = []
    for seed, (s, i) in enumerate(zip(seq, integ)):
        for method, score in (("Sequential", s), ("Integrated", i)):
            final = dict(makespan=score, wait=seed, recharges=seed + 1, max_trip_energy=9)
            rows.append(dict(
                instance=name, n=n, seed=seed, method=method, initial_hash=f"start_{seed}",
                iterations=seed + 10, search_cpu_s=20, final_cpu_s=1, total_cpu_s=21,
                job_cpu_s=23, wall_s=24, final=final,
                checkpoints={str(t): dict(final, makespan=score + 600 - t)
                             for t in (60, 120, 300, 600)},
            ))
    return rows


class TestReport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "tables"

    def read(self, name):
        with (self.out / (name + ".csv")).open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.assertTrue(reader.fieldnames)
            return list(reader)

    def test_resume_and_unmatched(self):
        rows = sample()
        export(rows[:-1], self.out)
        self.assertEqual(len(self.read("runs")), 9)
        self.assertEqual(len(self.read("paired")), 4)
        for table in ("instances", "summary", "checkpoints"):
            self.assertEqual(self.read(table), [])
        rows[-1]["initial_hash"] = "different"
        export(rows, self.out)
        self.assertEqual(len(self.read("paired")), 4)
        self.assertEqual(self.read("instances"), [])
        rows[-1]["initial_hash"] = rows[-2]["initial_hash"]
        export(rows, self.out)
        self.assertEqual(len(self.read("instances")), 1)
        export([], self.out)
        for table in ("runs", "paired", "instances", "summary", "checkpoints"):
            self.assertEqual(self.read(table), [])

    def test_ratios_of_means_and_equally_weighted_instances(self):
        seq = [100, 200, 200, 200, 300]
        a = sample(seq=seq, integ=[100] * 5)
        b = sample("b", 107, [1000] * 5, [1100] * 5)
        c = sample("c", 55, integ=[100 + 1e-8] * 5)
        export(reversed(a + b + c + sample("partial")[:8]), self.out)
        self.assertEqual(len(self.read("paired")), 19)
        first, _, last = self.read("instances")
        self.assertEqual(float(first["s_mean"]), 200)
        self.assertAlmostEqual(float(first["s_sd"]), stdev(seq))
        self.assertEqual(float(first["gain_pct"]), 50)
        self.assertEqual(float(first["s_wait"]), 2)
        self.assertEqual(float(first["i_recharges"]), 3)
        self.assertEqual(float(first["s_total_cpu_s"]), 21)
        self.assertEqual(last["outcome"], "tie")
        summary = {r["scale"]: r for r in self.read("summary")}
        self.assertAlmostEqual(float(summary["52-55"]["mean_gain_pct"]), 25)
        self.assertEqual(float(summary["103-107"]["mean_gain_pct"]), -10)
        total = summary["all"]
        self.assertEqual((total["instances"], total["pairs"]), ("3", "15"))
        self.assertAlmostEqual(float(total["mean_gain_pct"]), 40 / 3)
        self.assertEqual([total[k] for k in ("wins", "ties", "losses")], ["1"] * 3)

    def test_checkpoints_require_all_five_pairs(self):
        rows = sample()
        del rows[7]["checkpoints"]["120"]
        export(rows, self.out)
        points = self.read("checkpoints")
        self.assertEqual([p["budget_s"] for p in points], ["60", "300", "600"])
        self.assertEqual(float(points[0]["gain_pct"]), 100 * 20 / 640)
        self.assertEqual(float(points[-1]["gain_pct"]), 20)
        self.assertEqual(len(self.read("instances")), 1)

    def test_duplicates_zero_and_rejection_before_write(self):
        rows = sample(seq=[0] * 5, integ=[0] * 5)
        export(rows + rows, self.out)
        self.assertEqual(len(self.read("paired")), 5)
        self.assertEqual(self.read("summary")[-1]["mean_gain_pct"], "")
        self.assertEqual(self.read("instances")[0]["outcome"], "tie")
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        with self.assertRaises(ValueError):
            export(rows + [dict(rows[0], iterations=99)], self.out)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
