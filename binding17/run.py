"""Recompute in-panel reassignment from the original ordered embeddings.

Only run with authorized access. The reproducibility bundle includes anonymous
outputs for replay.py, not text, example identities or embeddings.
"""
from pathlib import Path
import sys, os, csv, hashlib, argparse
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
from numba import njit
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
CODE=BASE/'code' if (BASE/'code').is_dir() else BASE
sys.path.insert(0,str(CODE))
from cross.public.readouts import choose,face,guarded,coordinate_scores,segment
from permutation import NREP, generators, cycle, support_key, lock

@njit
def scores(d,L,i,j,k,x,q):
    if guarded(L[i,j],L[i,k],L[j,k]):
        E,_,T=coordinate_scores(x,q,i,j,k)
        return E,T
    E=min(segment(d[i],d[j],L[i,j])[0],segment(d[i],d[k],L[i,k])[0],segment(d[j],d[k],L[j,k])[0])
    return E,face(d,L,i,j,k,x,q)

@njit
def original(D,L,x,q):
    v=np.empty((2,len(q),3),np.int32)
    val=np.empty((4,len(q)))
    for row in range(len(q)):
        for j in range(2):
            score,a,b,c=choose(D[row],L,3+j,6,x,q[row])
            assert a!=b and a!=c and b!=c and min(a,b,c)>=0
            v[j,row,0],v[j,row,1],v[j,row,2]=a,b,c
            e,t=scores(D[row],L,a,b,c,x,q[row])
            assert abs(score-t)<1.e-12
            val[2*j,row]=e
            val[2*j+1,row]=t
    return v,val

@njit
def transfer(D,L,x,q,v,donors,cls,low,pred):
    # Refit at the receiving q. A stored distance from the donor is never used.
    for rep in range(len(donors)):
        for r in range(len(q)):
            j=donors[rep,r]
            a,b,c=v[j,0],v[j,1],v[j,2]
            e,t=scores(D[r],L,a,b,c,x,q[r])
            if e<low[0,rep,r]:
                low[0,rep,r]=e;pred[0,rep,r]=cls
            if t<low[1,rep,r]:
                low[1,rep,r]=t;pred[1,rep,r]=cls

def predict(x,q,cuts,panel):
    n=len(q); nc=len(cuts)-1
    assert np.diff(cuts).min()>=3 and nc<255
    orig=np.empty((4,nc,n))
    support=np.empty((nc,2,n,3),np.uint16)
    low=np.full((6,NREP,n),np.inf)
    pred=np.full(low.shape,255,np.uint8)
    streams=[generators(panel,kind) for kind in range(2)]
    changed=np.zeros((3,NREP),np.int32)
    eligible=np.zeros(2,np.int32)
    # First pass: recover untouched winners to measure exposure on their own supports.
    cache=[]
    for c,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        X=x[lo:hi]
        D=np.ascontiguousarray(2.-2.*(q@X.T))
        L=np.maximum(0.,2.-2.*(X@X.T)); np.fill_diagonal(L,0.)
        v,val=original(D,L,X,q)
        assert np.array_equal(v[0,:,0],v[1,:,0]) and v.max()<65535
        support[c]=v
        orig[:,c]=val
        cache.append((X,D,L))
    base=orig.argmin(axis=1).astype('u1')
    exposed=np.zeros((3,NREP),np.int32)
    digests=[hashlib.sha256(),hashlib.sha256()]
    for c,(X,D,L) in enumerate(cache):
        v=support[c].astype(np.int32)
        for kind in (0,1):
            group=v[0,:,0] if kind==0 else v[1,:,0].astype('i8')*65536+v[1,:,1]
            donor,nelig=cycle(group,streams[kind])
            eligible[kind]+=nelig
            digests[kind].update(donor.tobytes())
            for arm in ((0,1) if kind==0 else (2,)):
                j=min(arm,1)
                key=support_key(v[j])
                delta=key[donor]!=key
                changed[arm]+=delta.sum(1,dtype='i4')
                exposed[arm]+=delta[:,base[2*j+1]==c].sum(1,dtype='i4')
                u=slice(2*arm,2*arm+2)
                transfer(D,L,X,q,v[j],donor,c,low[u],pred[u])
    assert pred.max()<nc and np.isfinite(low).all()
    return dict(base=base,pred=pred,eligible=eligible,changed=changed,exposed=exposed,
                support=support,donor_sha=np.array([d.hexdigest() for d in digests]))

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--inputs',type=Path,required=True)
    arg.add_argument('--out',type=Path,required=True)
    args=arg.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    lock()
    for panel,h in enumerate(csv.DictReader((BASE/'revision/public/inputs.csv').open())):
        k=h['task']+'-'+h['budget']
        dst=args.out/(k+'.npz')
        if dst.exists():raise FileExistsError(dst)
        with np.load(args.inputs/(k+'.npz'),allow_pickle=False) as z:
            x,q,cuts=[np.ascontiguousarray(z[v]) for v in ('x','q','cuts')]
            for name,a in zip(('x','q','cuts'),(x,q,cuts)):
                assert hashlib.sha256(a.tobytes()).hexdigest()==h[name]
            print('locked inputs',k,len(q),len(cuts)-1,flush=True)
            output=predict(x,q,cuts,panel)
            # Reference labels are accessed only after every assignment and prediction.
            gold=z['gold']
            assert hashlib.sha256(gold.tobytes()).hexdigest()==h['gold']
            assert np.all((0<=gold)&(gold<len(cuts)-1))
            np.savez_compressed(dst,**output,gold=gold.astype('u1'),sizes=np.diff(cuts))
    print('PASS 14 panels written')
if __name__=='__main__':main()
