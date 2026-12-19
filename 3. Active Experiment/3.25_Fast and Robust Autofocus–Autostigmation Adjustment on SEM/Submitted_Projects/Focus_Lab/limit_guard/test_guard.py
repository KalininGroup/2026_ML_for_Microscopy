import unittest
from .guard import Bounds, run_search, ZERO


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.box=Bounds((-2,-3,-1),(2,3,1))

    def test_drop_in(self):
        seen=[]
        def action(p,d):seen.append((p,d));return d
        self.assertIsNone(self.box.wrap(action,outside='skip')(ZERO,(3,0,0)))
        self.assertEqual(seen,[])
        with self.assertRaises(ValueError):self.box.wrap(action)(ZERO,(3,0,0))
        self.assertEqual(self.box.wrap(action,outside='clip')((1,2,-1),(2,2,-2)),(1,1,0))
        self.assertEqual(self.box.wrap(action)(ZERO,(-1,1,1)),(-1,1,1))
        with self.assertRaises(ValueError):self.box.step((9,0,0),ZERO)
        with self.assertRaises(TypeError):self.box.step(ZERO,(.9,0,0))

    def test_skip_missing_pair(self):
        def forbidden(*args):raise AssertionError('No legal pair')
        a=run_search(lambda p:p,lambda p:-sum(map(abs,p)),Bounds(ZERO,(2,2,2)),correction=forbidden)
        self.assertEqual(a.position,ZERO)

    def test_no_interior_regression(self):
        for steps in [(1,),(2,1),(3,1)]:
            for delta in [None, lambda a,b:(0,1,0), lambda a,b:ZERO]:
                def trajectory(bounds):
                    return run_search(lambda p:p,lambda p:-sum((v-x)**2 for v,x in zip(p,(1,-1,2))),
                                      bounds,correction=delta,steps=steps)
                self.assertEqual(trajectory(None),trajectory(Bounds((-9,)*3,(9,)*3)))

    def test_clipping_and_budget(self):
        for cap in range(1,26):
            calls=[]
            def request(p):
                self.assertTrue(self.box.contains(p))
                calls.append(p)
                return p
            r=run_search(request,lambda p:sum(p),self.box,correction=lambda a,b:(3,3,3),cap=cap)
            self.assertLessEqual(r.requests,cap)
            self.assertEqual(tuple(calls),r.path)
            self.assertEqual(calls[-1],r.position)
            if cap>=4:self.assertIn('clipped landing',r.operations)

    def test_bad_score_on_every_operation(self):
        opts=dict(limits=self.box,correction=lambda a,b:(1,0,0))
        clean=run_search(lambda p:p,lambda p:-sum(map(abs,p)),**opts)
        self.assertIn('return',clean.operations)
        for bad in (float('nan'),float('inf'),-float('inf'),None,True):
            for i in range(clean.requests):
                calls=[]
                def acquire(q):
                    calls.append(q)
                    return q
                r=run_search(acquire,lambda p: bad if len(calls)==i+1 else -sum(map(abs,p)),**opts)
                self.assertEqual(r.reason,'measurement_failure')
                self.assertEqual(r.position,clean.path[i])
                self.assertEqual(tuple(calls),clean.path[:i+1])
                self.assertEqual(r.requests,i+1)

    def test_callback_errors_abort_without_retry(self):
        for fail in ('acquire','score','correct'):
            calls=[]
            def callback(kind,value):
                calls.append(kind)
                if kind==fail:raise OSError(kind)
                return value
            with self.assertRaisesRegex(OSError,fail):
                run_search(lambda p:callback('acquire',p),lambda p:callback('score',0),
                           self.box,correction=lambda a,b:callback('correct',ZERO))
            self.assertEqual(calls[-1],fail)
            self.assertEqual(calls.count(fail),1)

    def test_blocked_partial_and_reversal(self):
        p=self.box.upper
        self.assertEqual(self.box.step(p,(2,0,0),outside='clip'),ZERO)
        self.assertEqual(self.box.step(p,(1,-1,2),outside='clip'),(0,-1,0))
        self.assertEqual(self.box.step(p,(-1,0,0)),(-1,0,0))
        self.assertIsNone(self.box.step(p,(2,0,0),outside='skip'))

    def test_optimum_on_face_or_corner(self):
        for target in [self.box.lower,self.box.upper,(2,0,1),(0,-3,0)]:
            r=run_search(lambda p:p,lambda p:-sum((a-b)**2 for a,b in zip(p,target)),
                         self.box,cap=50)
            self.assertEqual((r.position,r.reason),(target,'fixed'))
            self.assertTrue(all(self.box.contains(p) for p in r.path))

    def test_invalid_prediction_retains_paid_trace(self):
        for value in (float('nan'),0.5,True,None):
            result=run_search(lambda p:p,lambda p:0,self.box,correction=lambda a,b:(value,0,0))
            self.assertEqual(result.reason,'invalid_correction')
            self.assertEqual(result.requests,3)
            self.assertEqual(result.position,(1,0,0))

    def test_skip_redundant_pair_and_landing(self):
        box=Bounds((-1,-3,-3),(1,0,3))
        opts=dict(acquire=lambda p:p,score=lambda p:-sum(map(abs,p)),limits=box)
        a=run_search(**opts,correction=lambda a,b:(0,2,0))
        b=run_search(**opts,correction=lambda a,b:(0,2,0),archived=True)
        self.assertEqual(a.operations.count('probe +'),1)
        self.assertEqual(b.operations.count('probe +'),2)
        c=run_search(**opts,correction=lambda a,b:(1,0,0))
        self.assertNotEqual(c.path[2],c.path[3])
        self.assertNotIn('land',c.operations)
