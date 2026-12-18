import unittest
from itertools import combinations
import numpy as np
from rtic import RTIC
from revision.public.kernels import sixcells


def point_on_hull(q, vertices):
    # Independent active-set solution by affine projection on every nonempty subset.
    best = np.inf
    for k in range(1, len(vertices)+1):
        for idx in combinations(range(len(vertices)), k):
            V = vertices[list(idx)]
            p = V[0]
            if k > 1:
                A = (V[1:] - p).T
                w = np.linalg.lstsq(A, q - p, rcond=None)[0]
                if min(w) < -1e-12 or sum(w) > 1+1e-12:
                    continue
                p = p + A @ w
            best = min(best, np.sum((q-p)**2))
    return best


class TestRTIC(unittest.TestCase):
    def test_small_and_tied(self):
        m = RTIC({'a':[[1, 0]],'b':[[1,0],[1,0]],'c':[[1,0]]*4})
        d=m.classify([1,0])
        self.assertEqual(d.label,'a')
        self.assertEqual(d.vertices,{'a':(0,), 'b':(0,1), 'c':(0,1,2)})
        self.assertFalse(m.certificate([1,0])[1])
        with self.assertRaises(ValueError):
            m.add('a',[[1,1]])
        with self.assertRaises(ValueError):
            m.add('d',[[1,1,1]])
        with self.assertRaises(ValueError):
            m.classify([0,0])
        with self.assertRaises(ValueError):
            m.classify([1,np.nan])
        m.add('d',[[0,1]])
        self.assertEqual(m.classify([0,1]).label,'d')

    def test_filled_beats_edges(self):
        q = np.ones(3)
        model = RTIC({'abc':np.eye(3)})
        s = model.compare(q)
        self.assertAlmostEqual(s['RE']['abc']-s['RT']['abc'],1/6)
        self.assertAlmostEqual(model.classify(q).scores['abc'],s['RT']['abc'])

    def test_certified_and_ordered(self):
        rng = np.random.default_rng(901)
        X = rng.normal(size=(24,10))
        X /= np.linalg.norm(X,axis=1,keepdims=True)
        Q = rng.normal(size=(36,10))
        Q /= np.linalg.norm(Q,axis=1,keepdims=True)
        cuts = np.array([0,7,15,24],dtype=np.int64)
        reg={str(j):X[a:b] for j,(a,b) in enumerate(zip(cuts,cuts[1:]))}
        model=RTIC(reg)
        scores=sixcells(X,Q,cuts)
        passed=0
        for i,q in enumerate(Q):
            decision=model.classify(q)
            check=model.compare(q)
            win,cert,_=model.certificate(q)
            self.assertEqual(win,decision.label)
            for k,key in enumerate(('NE','NS','NT','RE','RS','RT')):
                np.testing.assert_allclose(list(check[key].values()),scores[i,:,k],rtol=0.,atol=1e-12)
            opt={}
            for c,x in reg.items():
                a,b,v=decision.vertices[c]
                self.assertEqual(a,(x@q).argmax())
                others=[j for j in range(len(x)) if j!=a]
                self.assertEqual(b,min(others,key=lambda j:point_on_hull(q,x[[a,j]])))
                self.assertAlmostEqual(decision.scores[c],point_on_hull(q,x[[a,b,v]]))
                self.assertAlmostEqual(decision.scores[c],check['RT'][c])
                opt[c]=min(point_on_hull(q,x[[a,b,j]]) for j in others if j!=b)
                self.assertLessEqual(opt[c],decision.scores[c]+1e-12)
            if cert:
                passed+=1
                self.assertEqual(win,min(opt,key=opt.get))
        self.assertGreater(passed,0)

if __name__=='__main__':
    unittest.main()
