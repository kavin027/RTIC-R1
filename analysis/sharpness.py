"""Independent geometric checks of the sharpness construction in Theorem 1 on unit inputs. No fitted parameters or corpus."""
import numpy as np
from itertools import combinations
from math import sqrt

def squared(r):
    return r @ r

def segment(q, a, b):
    d = b-a
    t = np.clip((q-a)@d/squared(d), 0., 1.) if squared(d)>0 else 0.
    p = a+t*d
    return squared(q-p), p

def triangle(q, a, b, v):
    F = np.column_stack([b-a,v-a])
    weights = np.linalg.lstsq(F, q-a, rcond=None)[0]
    candidates = [segment(q,*e)[0] for e in combinations([a,b,v],2)]
    if min(weights)>=0 and sum(weights)<=1:
        candidates.append(squared(q-a-F@weights))
    return min(candidates)

def test(k,rho,beta):
    x=.5
    d=sqrt(1-x*x)
    V=(k+sqrt((1-k)*(4-k)))/2
    S=sqrt(1-V**2)
    tau=.25*sqrt((1-V)/(1+V))
    points=np.array([[1.,0,0,0],[-1.,0,0,0],[x,d*sqrt(rho),d*sqrt(1-rho),0],
                     [V,S,0,0],[x,tau,0,sqrt(d*d-tau*tau)]])
    a,b,w,v,q=points=np.column_stack([beta*points,sqrt(1-beta**2)*np.ones(5)])
    np.testing.assert_allclose(np.linalg.norm(points,axis=1),1.,atol=1e-14,rtol=0)
    assert all(squared(q-a)<squared(q-z) for z in [b,w,v])
    R,y=segment(q,a,b)
    assert all(R<segment(q,a,z)[0] for z in [w,v])
    # Recover gains by projecting in ambient coordinates, independent of the proof.
    unit=(beta*tau)**2
    delta,Delta,kappa=[],[],[]
    for z in (w,v):
        delta.append((R-segment(q,y,z)[0])/unit)
        Delta.append((R-triangle(q,a,b,z))/unit)
        kappa.append(1-((z-y)@(b-a))**2/(squared(z-y)*squared(b-a)))
    observed=np.array([delta,Delta,kappa])
    expected=np.array([[rho,k],[rho,1],[1,k]])
    np.testing.assert_allclose(observed,expected,atol=1e-9,rtol=0)
    assert Delta[0]<Delta[1]
    # An exact tie is an algebraic property. The two floating values need not be identical.
    if rho==k:
        assert abs(delta[0]-delta[1])<1e-9
    else:
        assert delta[0]>delta[1]
    assert abs(Delta[0]/Delta[1]-rho)<1e-9
    return abs(observed-expected).max()

if __name__=='__main__':
    errors=[]
    for k in [.005,.05,.2,.45,.5,.75,.9,.99]:
        for beta in [1.,.25]:
            for rho in [k,k+.001*(1-k)]+([2*k] if k<.5 else []):
                errors.append(test(k,rho,beta))
    print('PASS the sharpness construction in Theorem 1:',len(errors),'configurations, maximum absolute error in normalized gains or angle factors',max(errors))
