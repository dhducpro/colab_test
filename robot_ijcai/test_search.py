import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'battery_main'))
import random,itertools,unittest
from search import joint_split, options, variant
from pdpcr.battery_moves import Split
from pdpcr.battery import to_vendor,minimum_capacity,verify_routes
from inputs import load
from methods import calvo_adapted,solve_tsr
from time import process_time
def S(a,b): return Split(0,1,'N','N','N',a,b)
class TestSearch(unittest.TestCase):
    def test_counterexample(self):
        groups=[[S(10,1)],[S(1,8),S(9,2)]]
        self.assertEqual(joint_split(groups,2)[0],12)
    def test_brute(self):
        rng=random.Random(31415)
        for _ in range(500):
            k=rng.randrange(1,7)
            groups=[[S(rng.randrange(20),rng.randrange(20)) for _ in range(rng.randrange(4))]
                    for _ in range(k)]
            r=rng.randint(1,k)
            brute=min((max(s.arrival for s in c)+max(s.continuation for s in c)
                       for ids in itertools.combinations(range(k),r)
                       for c in itertools.product(*(groups[i] for i in ids))),default=None)
            result=joint_split(groups,r)
            self.assertEqual(None if result is None else result[0],brute)
    def test_search(self):
        ins=load('lc102'); q=minimum_capacity(ins)*1.15
        v=to_vendor(ins,q,15);v.integrated=True;init=calvo_adapted(v)
        for joint,sync in [(True,False),(False,True),(True,True)]:
            start=process_time()
            with variant(joint,sync):
                result=solve_tsr(v,init,0,start+4,start,3)
            self.assertLessEqual(verify_routes(ins,q,15,result.state[2])['makespan'],
                                 init[1].cmax+1e-6)
if __name__=='__main__': unittest.main()
