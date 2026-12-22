"""Feasibility, matching, clocks, adaptation and resume regression tests."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import process_time
import unittest

from inputs import NAMES, load
from methods import (calvo_adapted, destroy_tasks, repair_tasks, solve_tsr, solve_alns)
from genetic import solve_ga
from pdpcr.battery import minimum_capacity, to_vendor, verify_routes
from pdpcr.core import Instance
from report import export
from run import atomic, key, manifest, plan, restore
from study import digest, run_one, validate


def line(tasks, requirements, m):
    points = [(0,0), *tasks, (0,0)]
    return Instance("tiny", m, [m,*requirements,m],
                    [abs(p-d) for p,d in points],
                    [[abs(d-p) for p,_ in points] for _,d in points])


def vendor(ins, q, theta):
    inst = to_vendor(ins, q, theta)
    inst.integrated = True
    return inst


class TestMethods(unittest.TestCase):
    def test_design_and_all_common_initial_schedules(self):
        self.assertEqual(len(plan(NAMES, list(range(5)))), 480)
        self.assertEqual(sum(m == "Calvo-adapted" for _,_,m in plan(NAMES, list(range(5)))), 30)
        for name in NAMES:
            ins = load(name)
            q = 1.15 * minimum_capacity(ins)
            a = calvo_adapted(vendor(ins, q, 15))
            b = calvo_adapted(vendor(ins, q, 15))
            self.assertEqual(a[2], b[2])
            self.assertAlmostEqual(verify_routes(ins,q,15,a[2])["makespan"], a[1].cmax)

    def test_all_robots_recharge_before_second_shared_task(self):
        ins = line([(0,2),(0,2)], [2,2], 2)
        result = calvo_adapted(vendor(ins,4,3))
        ref = verify_routes(ins,4,3,result[2])
        self.assertEqual(ref["makespan"],11)
        self.assertEqual(ref["recharges"],2)
        self.assertEqual(ref["starts"][2],7)
        no_limit = calvo_adapted(vendor(ins,100,3))
        self.assertEqual(verify_routes(ins,100,3,no_limit[2])["recharges"],0)

    def test_every_alns_destroy_repair_combination_restores_coalitions(self):
        ins = line([(0,2),(2,-1),(-1,0),(0,-2)], [1,2,1,2], 3)
        inst = vendor(ins,10,3)
        initial = calvo_adapted(inst)
        original = deepcopy(initial[2])
        for destroy in ("random","worst","related","charging"):
            for repair in ("greedy","regret2"):
                rng = random.Random(4)
                partial, missing = destroy_tasks(inst, initial, destroy, 3, rng)
                candidate = repair_tasks(inst, partial, missing, repair, rng, process_time()+3)
                self.assertIsNotNone(candidate, (destroy,repair))
                ref = verify_routes(ins,10,3,candidate[2])
                self.assertAlmostEqual(ref["makespan"],candidate[1].cmax)
                self.assertEqual(initial[2], original)
        self.assertIsNone(repair_tasks(inst, initial[0], [1], "greedy", random.Random(0),0))

    def test_searches_preserve_initial_and_monotone_feasible_incumbents(self):
        ins = line([(0,2),(2,-1),(-1,0),(0,-2)], [1,2,1,2], 3)
        inst = vendor(ins,10,3)
        initial = calvo_adapted(inst)
        original = deepcopy(initial[2])
        for solver in (solve_tsr,solve_alns,solve_ga):
            start = process_time()
            result = solver(inst,initial,0,start+5,start,max_iterations=30)
            self.assertEqual(initial[2],original)
            self.assertLessEqual(result.state[1].cmax,initial[1].cmax)
            ref = verify_routes(ins,10,3,result.state[2])
            self.assertAlmostEqual(result.state[1].cmax,ref["makespan"])
            self.assertTrue(all(b[2] <= a[2] for a,b in zip(result.trace,result.trace[1:])))
            if solver == solve_alns:
                self.assertGreater(result.stats["weight_updates"],0)

    def test_real_cpu_stop_and_replay(self):
        cfg = manifest(["lc102"],[0],1.5,1.15,15)
        for method in ("Calvo-adapted","TSR","ALNS","GA"):
            job = ("lc102",0,method)
            row = run_one(job,cfg)
            validate(row,job,cfg)
            self.assertLessEqual(row["solver_cpu_s"],1.501)

    def test_resume_corruption_and_complete_only_reports(self):
        cfg = manifest(["lc102"],[0,1],5,1.15,15,2)
        with TemporaryDirectory() as folder:
            out = Path(folder)
            jobs_folder = out/"jobs"
            jobs_folder.mkdir()
            jobs = plan(["lc102"],[0,1])
            saved = []
            for job in jobs:
                row = run_one(job,cfg)
                saved.append(row)
                atomic(jobs_folder/(key(job)+".json"),dict(row,checksum=digest(row)))
            self.assertEqual(len(restore(jobs_folder,cfg)),7)
            export(saved[:-1],out,[0,1])
            with (out/"main_table.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),0)
            export(saved,out,[0,1])
            with (out/"main_table.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),1)
            with (out/"instances.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({r["method"]:int(r["runs"]) for r in rows},
                             {"TSR":2,"ALNS":2,"GA":2,"Calvo-adapted":1})
            with (out/"main_table.csv").open() as f:
                main = list(csv.DictReader(f))[0]
            self.assertAlmostEqual(float(main['ga_mean']),
                                   sum(r['final']['makespan'] for r in saved if r['method']=='GA')/2)
            with (out/"paired.csv").open() as f:
                pairs = list(csv.DictReader(f))
            self.assertEqual(len(pairs),4)
            self.assertEqual({p['reference'] for p in pairs},{'ALNS','GA'})
            with (out/"anytime.csv").open() as f:
                snapshots = list(csv.DictReader(f))
            self.assertEqual(len(snapshots),7)
            self.assertTrue(all(float(r['cpu_s'])==5 for r in snapshots))
            row = saved[0]
            row["final"]["makespan"] += 1
            atomic(jobs_folder/(key(jobs[0])+".json"),dict(row,checksum=digest(row)))
            with self.assertRaisesRegex(RuntimeError,"Invalid saved result"):
                restore(jobs_folder,cfg)
            self.assertTrue((jobs_folder/(key(jobs[0])+".json")).exists())


if __name__ == "__main__":
    unittest.main()
