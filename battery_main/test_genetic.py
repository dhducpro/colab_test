"""Independent GA checks: cooperative coverage, energy, crossover and clocks."""
from copy import deepcopy
import random
from time import process_time
import unittest
from unittest.mock import patch

from genetic import Genome, crossover, decode, encode, mutate, random_genome, solve_ga
from inputs import NAMES, load
from methods import calvo_adapted
from pdpcr.battery import minimum_capacity, verify_routes
from test_methods import line, vendor


class TestGenetic(unittest.TestCase):
    def test_initial_encoding_preserves_every_robot_route_all_instances(self):
        for name in NAMES:
            ins = load(name)
            q = 1.15 * minimum_capacity(ins)
            inst = vendor(ins,q,15)
            initial = calvo_adapted(inst)
            state = decode(inst,encode(inst,initial))
            self.assertEqual(state[2],initial[2],name)
            self.assertAlmostEqual(state[1].cmax,initial[1].cmax)

    def test_random_crossed_and_mutated_genomes_replay_with_tight_battery(self):
        ins = line([(0,2),(2,-1),(-1,0),(0,-2),(1,-2),(0,1)], [1,2,1,2,3,1], 3)
        q = minimum_capacity(ins)
        inst, rng = vendor(ins,q,3), random.Random(19)
        initial = calvo_adapted(inst)
        original = deepcopy(initial[2])
        a, b = encode(inst,initial), random_genome(inst,rng)
        for _ in range(120):
            child = mutate(inst,crossover(a,b,rng),rng)
            state = decode(inst,child)
            ref = verify_routes(ins,q,3,state[2])
            self.assertAlmostEqual(ref['makespan'],state[1].cmax)
            self.assertLessEqual(ref['max_trip_energy'],q+1e-7)
            a, b = b, child
        self.assertEqual(initial[2],original)

    def test_optional_charging_and_joint_starts(self):
        ins = line([(0,2),(0,2)], [2,2], 2)
        inst = vendor(ins,8,3)
        genome = Genome((1,2),((0,1),(0,1)),(0,1))
        state = decode(inst,genome)
        self.assertEqual(state[2][0][1],(2,'R'))
        self.assertEqual(state[2][1][1],(2,'N'))
        ref = verify_routes(ins,8,3,state[2])
        self.assertEqual(ref['recharges'],1)
        self.assertEqual(ref['starts'][2],7)
        self.assertEqual(ref['makespan'],11)

    def test_invalid_genes_and_expired_deadline(self):
        ins = line([(0,2),(0,2)], [2,2], 2)
        inst = vendor(ins,4,3)
        for bad in (Genome((1,1),((0,1),(0,1)),(0,0)),
                    Genome((1,2),((0,0),(0,1)),(0,0))):
            with self.assertRaises(ValueError):
                decode(inst,bad)
        initial = calvo_adapted(inst)
        self.assertIsNone(decode(inst,encode(inst,initial),0))
        start = process_time()
        result = solve_ga(inst,initial,0,start,start)
        self.assertEqual(result.state[2],initial[2])

    def test_adaptive_decoder_changes_teams_and_uses_idle_robots(self):
        ins = line([(0,2)]*3, [1,1,1], 3)
        inst = vendor(ins,100,3)
        literal = Genome((1,2,3),((0,),(0,),(0,)),(0,0,0))
        flexible = Genome(literal.order,literal.teams,literal.charges,(True,)*3)
        fixed, adaptive = decode(inst,literal), decode(inst,flexible)
        self.assertEqual(fixed[1].cmax,12)
        self.assertEqual(adaptive[1].cmax,4)
        self.assertTrue(all(len(row)==2 for row in adaptive[2]))
        verify_routes(ins,100,3,adaptive[2])

    def test_fixed_generation_seed_is_reproducible(self):
        ins = line([(0,2),(2,-1),(-1,0),(0,-2)], [1,2,1,2], 3)
        inst = vendor(ins,10,3)
        initial = calvo_adapted(inst)
        results=[]
        for _ in range(2):
            start=process_time()
            results.append(solve_ga(inst,initial,3,start+5,start,max_iterations=6))
        self.assertEqual(results[0].state[2],results[1].state[2])
        self.assertEqual(results[0].stats,results[1].stats)

    def test_crossover_is_used_and_does_not_call_other_search_moves(self):
        ins = line([(0,2),(2,-1),(-1,0),(0,-2)], [1,2,1,2], 3)
        inst = vendor(ins,10,3)
        initial = calvo_adapted(inst)
        start = process_time()
        with patch('methods.destroy_tasks',side_effect=AssertionError('ALNS move called')), \
             patch('methods.insertion_options',side_effect=AssertionError('shared insertion called')):
            result = solve_ga(inst,initial,2,start+3,start,max_iterations=8)
        self.assertGreater(result.stats['evaluations'],32)
        self.assertGreater(result.stats['crossovers'],0)
        self.assertGreater(result.stats['mutations'],0)
        self.assertEqual(result.stats['initial_population'],32)
        self.assertLessEqual(result.state[1].cmax,initial[1].cmax)
        verify_routes(ins,10,3,result.state[2])


if __name__ == '__main__':
    unittest.main()
