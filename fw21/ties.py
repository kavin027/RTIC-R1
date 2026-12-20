"""MICCS Cap-10, fixed CES pair. One shared random priority per registry record per draw."""
from pathlib import Path
import sys,csv
import numpy as np
from numba import njit
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from cross20.score import fits
from cross.public.readouts import choose,segment
from anchor19.geometry import load
@njit
def scores(q,x,d,L):
    T=np.full(d.shape,np.inf)
    first=np.zeros(len(q))
    for i in range(len(q)):
        _,a,b,_=choose(d[i],L,4,6,x,q[i])
        D,t=segment(d[i,a],d[i,b],L[a,b])
        e=np.full(len(x),np.inf)
        for k in range(len(x)):
            if k!=a and k!=b:
                ed,_,t0=fits(d[i],L,x,q[i],a,b,k,D,t)
                e[k]=ed
                T[i,k]=t0
        first[i]=e.min()
        for k in range(len(x)):
            if e[k]!=first[i]:T[i,k]=np.inf
    return T,first

@njit
def predictions(a,order):
    win=np.full((len(order),len(a)),-1,np.int32)
    for z in range(len(order)):
        for i in range(len(a)):
            best=np.inf
            for c in range(a.shape[1]):
                for j in order[z,c]:
                    v=a[i,c,j]
                    if v<np.inf:
                        if v<best:win[z,i]=c;best=v
                        break
    return win

def generate(path):
    row=next(h for h in csv.DictReader((here.parent/'revision/public/inputs.csv').open()) if h['task']=='MICCS' and h['budget']=='cap10')
    x,q,cuts,g=load(path,row)
    A=[];B=[]
    assert (np.diff(cuts)==10).all() and len(cuts)==18
    for l,h in zip(cuts,cuts[1:]):
        v=x[l:h]
        L=np.maximum(0.,2.-2.*(v@v.T))
        np.fill_diagonal(L,0.)
        z,b=scores(q,v,np.ascontiguousarray(2.-2.*(q@v.T)),L)
        A.append(z); B.append(b)
    A=np.stack(A,1)
    assert np.sum(np.isfinite(A).sum(2)==8)==132016
    assert (np.stack(B,1).argmin(1)==g).sum()==4275
    order=np.empty((102,17,10),np.int64)
    order[0]=np.arange(10);order[1]=np.arange(9,-1,-1)
    order[2:]=np.random.default_rng(20261221).random((100,17,10)).argsort(axis=2,kind='stable')
    win=predictions(A,order)
    assert np.min(win)>=0
    return np.sum(win==g,axis=1)
if __name__=="__main__":
    f=here/'tie_priority.csv'
    if len(sys.argv)>1:
        a=generate(Path(sys.argv[1]))
        if not f.exists():
            with f.open('x',newline='') as h:
                w=csv.writer(h,lineterminator='\n');w.writerow(['rule','correct'])
                w.writerows(zip(['first','last']+[f'priority_{j+1}' for j in range(100)],a))
        np.testing.assert_array_equal(a,np.loadtxt(f,delimiter=',',skiprows=1,usecols=[1]))
    a=np.loadtxt(f,delimiter=',',skiprows=1,usecols=[1]).astype(int)
    assert len(a)==102 and list(a[:2])==[4335,4475]
    print('Correct counts over 100 shared priority draws, min/quartiles/max',np.percentile(a[2:],[0,25,50,75,100]))
    print('Number at or below first, last, S tiebreak, CES',[(a[2:]<=k).sum().item() for k in [4335,4475,4548,4552]])
