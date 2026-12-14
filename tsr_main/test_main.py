"""Regression tests for pairing, charge blindness, timing and resume."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from time import process_time

from experiment import ITERATIONS, run_one, validate, digest
from inputs import NAMES, PILOT, load
from pdpcr.battery import minimum_capacity, verify_routes
from run import atomic, manifest, plan, restore
from search import METHODS, order_only, search, snapshot


class TestStudy(unittest.TestCase):
    def test_design(self):
        first, rest = plan()
        self.assertEqual(ITERATIONS, 5000)
        self.assertEqual({(a,b,c) for a in NAMES for b in range(5) for c in METHODS},
                         set(first + rest))
        self.assertEqual(len(first), 12)
        self.assertEqual(len(rest), 288)
        self.assertEqual({a for a,b,c in first}, set(PILOT))
        self.assertEqual(len(set(NAMES)), 30)
        sizes = []
        for name in NAMES:
            ins = load(name)
            self.assertEqual(ins.robots, 10)
            self.assertTrue(all(1 <= x <= 5 for x in ins.requirements[1:-1]))
            sizes.append(ins.n)
        self.assertEqual(sum(52 <= n <= 55 for n in sizes), 15)
        self.assertEqual(sum(103 <= n <= 107 for n in sizes), 15)
        self.assertEqual(sum(sizes), 2373)

    def test_cutoff(self):
        h = [(0., 0), (54., 2), (54.00001, 3), (80., 4)]
        self.assertEqual(snapshot(h, 54.)[1], 2)
        self.assertEqual(snapshot(h, 540.)[1], 4)

    def test_sequential_does_not_consult_charge_cost(self):
        ins = load("lc102")
        q = minimum_capacity(ins)
        a, b = [search(ins, "Sequential", 2, capacity, duration, 4, process_time())[0]
                for capacity, duration in ((q, 125), (1000*q, 0))]
        self.assertEqual([r[1:] for r in a], [r[1:] for r in b])
        self.assertTrue(all(kind == "N" for rec in a for route in rec[-1] for _, kind in route))
        integrated, _ = search(ins, "Integrated", 2, q, 15, 3, process_time())
        self.assertEqual(order_only(a[0][-1]), order_only(integrated[0][-1]))
        for rec in integrated:
            ref = verify_routes(ins, q, 15, rec[-1])
            self.assertAlmostEqual(ref["makespan"], rec[2])

    def test_one_saved_job_and_one_interruption(self):
        from run import key
        jobs = plan()[0][:2]
        cfg = manifest(jobs, 2)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = run_one(jobs[0], cfg["signature"], 2)
            atomic(folder / (key(jobs[0])+".json"), dict(row, checksum=digest(row)))
            (folder / "partial-test.tmp").write_text('{"seed":')
            saved = restore(folder, jobs, cfg)
            self.assertEqual(list(saved), [jobs[0]])
            bad = saved[jobs[0]]
            bad["final"]["makespan"] += 1
            with self.assertRaises(ValueError):
                validate(bad, jobs[0], cfg["signature"], 2)
            with self.assertRaises(ValueError):
                validate(row, jobs[0], cfg["signature"], 5000)


if __name__ == "__main__":
    unittest.main()

