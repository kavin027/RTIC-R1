"""Check an edge tie that can change the winning class, with fixed first pair."""
import sys
from pathlib import Path
import numpy as np
from math import sqrt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cross20'))
from score import evaluate


def check():
    # Orthogonal vertices form an equilateral triangle. Insert the antipode
    # before the final vertex. The competitor has an intermediate residual.
    a,b,v = np.eye(3)
    q = (a+b+v)/sqrt(3)
    normal = (a-b)/sqrt(2)
    bound = 1.5-2/sqrt(3)
    inner = bound-1/6
    z = 1-(inner+bound)/4
    rival = z*q + sqrt(1-z*z)*normal
    for order in ((-q,v),(v,-q)):
        x = np.stack([a,b,*order,rival])
        out=evaluate(x,q[None],np.array([0,4,5]))
        pred=dict(zip(out['cells'],out['pred'][0]))
        assert pred['EE']==1 and pred['ST']==0 and pred['TT']==0
        assert pred['ET']==int(order[0]@q<0)
        assert pred['XT']==1-pred['ET']
        assert out['flat'][0,0].tolist()==[True,False,False]
        assert out['multiplicity'][0,0].tolist()==[2,1,1]
        assert inner < ((q-rival)**2).sum() < bound
    print("PASS edge tie, sequential direction and triangle decision in either order")


if __name__=="__main__":
    check()
