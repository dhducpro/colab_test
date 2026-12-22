"""Small synthetic fixed-route charging tests. Run with python -m unittest test_charging."""

import unittest
from copy import deepcopy
from time import process_time
from unittest.mock import patch

from charging import optimize
from pdpcr.battery import verify_routes
from pdpcr.core import Instance


def line(tasks, requirements, m):
    """Directed pickup-to-delivery tasks on a line. The depot is at 0."""
    points = [(0, 0), *tasks, (0, 0)]
    return Instance("tiny", m, [m, *requirements, m],
                    [abs(p - d) for p, d in points],
                    [[abs(d - p) for p, _ in points] for _, d in points])


def synchronized():
    # Robot 1 first takes a long trip in the other direction. Robot 0
    # can hide a longer charging detour in the wait before shared task 2.
    ins = line([(0, 3), (2, 0), (0, 2), (0, -4)], [1, 2, 1, 1], 2)
    routes = [[(1, "N"), (2, "N"), (3, "N"), (5, "N")],
              [(4, "N"), (2, "N"), (5, "N")]]
    return ins, routes


class TestCharging(unittest.TestCase):
    def solve(self, ins, routes, q, theta, deadline=None):
        original = deepcopy(routes)
        if deadline is None:
            deadline = process_time() + 1.0
        out = optimize(ins, routes, q, theta, deadline)
        self.assertEqual(original, routes)
        self.assertIsNot(out, routes)
        self.assertTrue(all(isinstance(step, tuple) for row in out for step in row))
        self.assertEqual([[j for j, _ in row] for row in out],
                         [[j for j, _ in row] for row in original])
        return out, verify_routes(ins, q, theta, out)

    def test_return_reserve_and_expired_deadline(self):
        ins = line([(0, -1), (0, 3)], [1, 1], 2)
        # Both jobs can be reached, but returning would need 8 units, not 6.
        routes = [[[1, "N"], [2, "N"], [3, "N"]], [[3, "N"]]]
        out, stats = self.solve(ins, routes, 6, 2, 0.0)
        self.assertEqual(out, [[(1, "N"), (2, "R"), (3, "N")], [(3, "N")]])
        self.assertEqual(stats["max_trip_energy"], 6)
        self.assertEqual(stats["makespan"], 10)

    def test_relocate_charge_before_shared_task(self):
        ins, routes = synchronized()
        _, greedy = self.solve(ins, routes, 8, 4, 0.0)
        out, revised = self.solve(ins, routes, 8, 4)
        self.assertEqual(greedy["makespan"], 24)
        self.assertEqual(revised["makespan"], 20)
        self.assertEqual(revised["starts"][2], 14)
        self.assertEqual(out[0][1:3], [(2, "R"), (3, "N")])

    def test_feasible_incumbent_beats_independent_split(self):
        ins, routes = synchronized()
        routes[0][1] = routes[1][1] = (2, "R")
        for deadline in (0.0, None):
            _, stats = self.solve(ins, routes, 8, 4, deadline)
            self.assertEqual(stats["makespan"], 20)

    def test_two_short_detours_beat_a_single_long_one(self):
        ins = line([(-4, -1), (-1, 6), (6, -1), (-1, -4)], [1] * 4, 1)
        routes = [[(1, "N"), (2, "N"), (3, "R"), (4, "N"), (5, "N")]]
        self.assertEqual(verify_routes(ins, 20, 2, routes)["makespan"], 42)
        out, stats = self.solve(ins, routes, 20, 2)
        self.assertEqual(stats["makespan"], 36)
        self.assertEqual([j for j, kind in out[0] if kind == "R"], [2, 4])

    def test_drop_redundant_charge(self):
        ins = line([(0, 1), (1, 2)], [1, 1], 1)
        routes = [[(1, "N"), (2, "R"), (3, "N")]]
        _, stats = self.solve(ins, routes, 4, 5)
        self.assertEqual(stats["recharges"], 0)
        self.assertEqual(stats["makespan"], 4)

    def test_deadline_during_optional_search(self):
        ins, routes = synchronized()
        with patch("charging.process_time", side_effect=[0.0, 0.0, 1.0]) as clock:
            _, stats = self.solve(ins, routes, 8, 4, deadline=1.0)
        self.assertEqual(clock.call_count, 3)
        self.assertEqual(stats["makespan"], 24)

    def test_invalid_task_coverage_and_impossible_capacity(self):
        ins, routes = synchronized()
        with self.assertRaises(ValueError):
            optimize(ins, routes, 7, 4, 0.0)
        routes[1].pop(1)
        with self.assertRaises(ValueError):
            optimize(ins, routes, 8, 4, 0.0)

    def test_synchronization_cycle_cannot_be_repaired(self):
        ins = line([(0, 1), (1, 0)], [2, 2], 2)
        routes = [[(1, "N"), (2, "N"), (3, "N")],
                  [(2, "N"), (1, "N"), (3, "N")]]
        with self.assertRaisesRegex(ValueError, "cyclic"):
            optimize(ins, routes, 8, 4, 0.0)


if __name__ == "__main__":
    unittest.main()
