"""Matched support/readout grid from unit vectors. No fitting or label access."""
from pathlib import Path
import csv
import hashlib
import os
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fw21.coordinate import coordinate
from cross.public.readouts import choose, face, segment, guarded, coordinate_scores

METHODS = "NE NS NT FE FS FT RE RS RT".split()
FLAGS = ("zero_trials revisits flat flat_positive flat_strict flat_index_mismatch "
         "identity_tests joint_pos2 joint_pos3 diff2 diff3 strict_split2 strict_split3").split()


@njit
def supports(D, L, X, Q, nearest):
    """R and N supports, with a fixed-pair exhaustive diagnostic never used in ranking."""
    n, m = D.shape
    V = np.full((n, 13), -1, dtype=np.int32)
    for r in range(n):
        d = D[r]
        _, i, j, k = choose(d, L, 4, 6, X, Q[r])  # mode 4 scans the full class
        V[r, 0], V[r, 1], V[r, 2] = i, j, k
        for s in range(min(3,m)):
            V[r, 3+s] = nearest[r,s]
        if m < 3:
            continue
        best = np.inf
        for v in range(m):
            if v==i or v==j:
                continue
            loss = face(d,L,i,j,v,X,Q[r])
            if loss < best:
                best = loss
                V[r,12] = v
    return V


@njit
def rescore(d,L,X,q,i,j,k):
    if j<0 or j==i:
        if k<0 or k==i:return d[i],d[i],d[i]
        j=k;k=-1
    r,t=segment(d[i],d[j],L[i,j])
    if k<0 or k==i or k==j:return r,r,r
    if guarded(L[i,j],L[i,k],L[j,k]):return coordinate_scores(X,q,i,j,k)
    ell=(1-t)*L[i,k]+t*L[j,k]-t*(1-t)*L[i,j]
    s=segment(r,d[k],ell)[0]
    e=min(r,segment(d[i],d[k],L[i,k])[0],segment(d[j],d[k],L[j,k])[0])
    return e,s,min(r,face(d,L,i,j,k,X,q))
@njit
def paths(D,Df,L,X,Q,V,mic):
    n=len(D);m=len(L)
    sc=np.empty((n,9))
    trials=np.full((n,2),-1,np.int32)
    steps=np.zeros((n,2))
    support=np.full((n,3),-1,np.int32)
    flags=np.zeros((n,13),np.int32)
    err=np.zeros((n,5))
    for r in range(n):
        d=D[r];df=Df[r];t0=df.argmin()
        i,j,k=V[r,3:6]
        assert d.argmin()==i
        sc[r,0],sc[r,1],sc[r,2]=rescore(d,L,X,Q[r],i,j,k)
        i,j,k=V[r,:3]
        sc[r,6],sc[r,7],sc[r,8]=rescore(d,L,X,Q[r],i,j,k)
        # F: same trials as original, store every trial plus support actually entered.
        score=df[t0];ell=L[t0].copy();support[r,0]=t0
        eligible=True
        for st in range(2):
            best=np.inf if mic else -np.inf
            b=-1
            for v in range(m):
                if mic:
                    key=df[v]-ell[v]
                    if key<best:best=key;b=v
                else:
                    key=(score+ell[v]-df[v])*.5
                    if key>best:best=key;b=v
            trials[r,st]=b
            new,t=segment(score,df[b],ell[b]);steps[r,st]=t
            if t<=0:
                flags[r,0]+=1
                if mic:break
            else:support[r,st+1]=b
            if b==t0 or (st==1 and b==trials[r,0]):flags[r,1]+=1
            if m>=3 and eligible and t0==i and t>0:
                v=j if st==0 else k
                hs=(score+ell[v]-df[v])*.5
                hf=(score+ell[b]-df[b])*.5
                if hs>1e-10 and hf>1e-10 and ell[v]>1e-12 and ell[b]>1e-12:
                    flags[r,7+st]+=1
                    if v!=b:
                        flags[r,9+st]+=1
                        # Strict split: larger unnormalized alignment vs larger normalized alignment
                        if hf>hs+1.e-10 and hs*hs/ell[v]>hf*hf/ell[b]+1.e-10:
                            flags[r,11+st]+=1
                            assert ell[b]>ell[v]
                        err[r,4]=max(err[r,4],hs-hf,hf*hf/ell[b]-hs*hs/ell[v])
            if t<=0 or b!=(j if st==0 else k):eligible=False
            if st==0:
                rr=ell[b]
                for h in range(m):ell[h]=(1.-t)*ell[h]+t*L[b,h]-t*(1.-t)*rr
            score=new
        fe,fs,ft=rescore(df,L,X,Q[r],t0,support[r,1],support[r,2])
        sc[r,3]=fe;sc[r,4]=fs;sc[r,5]=ft
        err[r,0]=abs(score-fs)
        if m<3:continue
        # R: no edge improvement and actual additional interior fit.
        A=L[i,j]
        R,t=segment(d[i],d[j],A)
        flat=True
        for v in range(m):
            if v!=i and v!=j and segment(d[j],d[v],L[j,v])[0]<R:
                flat=False;break
        flags[r,2]=int(flat)
        flags[r,3]=int(flat and sc[r,7]<R)
        flags[r,4]=int(flat and R-sc[r,7]>1.e-10)
        flags[r,5]=int(flat and V[r,12]!=k)
        if flat and t>0. and A>1e-12:
            for v in range(m):
                if v==i or v==j:continue
                B=L[i,v];C=L[j,v]
                lv=(1-t)*B+t*C-t*(1-t)*A
                hv=.5*(R+lv-d[v])
                if hv<=1.e-10 or guarded(A,B,C) or lv<=1.e-12:continue
                mv=(A*B-(.5*(A+B-C))**2)/A
                delta=R-segment(R,d[v],lv)[0]
                Delta=R-face(d,L,i,j,v,X,Q[r])
                err[r,1]=max(err[r,1],abs(Delta-hv*hv/mv))
                err[r,2]=max(err[r,2],abs(delta-mv/lv*Delta))
                err[r,3]=max(err[r,3],abs(delta-hv*hv/lv))
                flags[r,6]+=1
    return sc,trials,steps,support,flags,err

def score(x, q, cuts, mic=False):
    """Scores, paths and diagnostics. Each class is one contiguous block of x."""
    x, q = (np.ascontiguousarray(arr, dtype=np.float64) for arr in (x,q))
    cuts = np.asarray(cuts)
    if (x.ndim != 2 or q.ndim != 2 or x.shape[1]!=q.shape[1] or not len(q)
            or any(not np.allclose(np.linalg.norm(arr,axis=1), 1., rtol=0., atol=1e-10)
                   for arr in (x,q))):
        raise ValueError("expected two nonempty, compatible matrices of unit vectors")
    if (cuts.ndim!=1 or cuts.dtype.kind not in "ui" or len(cuts)<2 or cuts[0]!=0
            or cuts[-1]!=len(x) or (cuts[1:]<=cuts[:-1]).any()):
        raise ValueError("invalid class boundaries")
    n, C = len(q), len(cuts)-1
    scores = np.empty((n,C,9))
    vertices = np.empty((n,C,3,3), np.int32)
    trials = np.empty((n,C,2), np.int32)
    steps = np.empty((n,C,2))
    flags = np.empty((n,C,len(FLAGS)), np.int32)
    err = np.empty((n,C,5))
    if mic:
        DF = 2.-2.*(q@x.T)
    for l,(a,b) in enumerate(zip(cuts,cuts[1:])):
        X = x[a:b]
        L = np.maximum(0.,2.-2.*(X@X.T))
        np.fill_diagonal(L,0.)
        D = np.ascontiguousarray(2.-2.*(q@X.T))
        FD = np.ascontiguousarray(DF[:,a:b]) if mic else D
        V = supports(D,L,X,q,np.argsort(D,axis=1,kind="stable")[:,:3])
        vertices[:,l,0], vertices[:,l,2] = V[:,3:6], V[:,:3]
        result = paths(D,FD,L,X,q,V,mic)
        scores[:,l],trials[:,l],steps[:,l],vertices[:,l,1],flags[:,l],err[:,l] = result
    if not np.isfinite(scores).all():
        raise ArithmeticError("nonfinite scores")
    return dict(pred=scores.argmin(1), scores=scores, vertices=vertices, trials=trials,
                steps=steps, flags=flags, err=err)


def read_table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return {(h["task"],h["budget"]):h for h in csv.DictReader(f)}


def replay_vectors(inputs, manifest):
    """Optional comparison on authorized, ordered vector files, without exporting rows."""
    history = read_table(HERE/"history.csv")
    for (task, budget), h in read_table(manifest).items():
        key = task+"-"+budget
        with np.load(inputs/(key+".npz"),allow_pickle=False) as z:
            x,q,c,y = arrays = [np.ascontiguousarray(z[k]) for k in ("x","q","cuts","gold")]
        for k,arr in zip(("x","q","cuts","gold"),arrays):
            if hashlib.sha256(arr.tobytes()).hexdigest()!=h[k]:
                raise ValueError(f"{key}: checksum mismatch in {k}")
        out = score(x,q,c,mic=task=="MICCS")
        expected = [int(history[task,budget][m]) for m in METHODS]
        np.testing.assert_array_equal((out["pred"]==y[:,None]).sum(axis=0),expected)
        s = out["scores"]
        if out["err"].max()>1.e-10 or (s[:,:,2::3]-np.minimum(s[:,:,::3],s[:,:,1::3])).max()>1.e-10:
            raise ArithmeticError(f"{key}: numerical audit failed")
        other = coordinate(x,q,c.astype(np.int64),out["vertices"].astype(np.int64))
        np.testing.assert_allclose(other,s,rtol=0,atol=1.e-10)
        np.testing.assert_array_equal(other.argmin(1),out["pred"])
        geo = read_table(HERE/"geometry.csv")[task,budget]
        counts = out["flags"].sum((0,1))
        np.testing.assert_array_equal(counts,[int(geo[m]) for m in FLAGS])
        for j, tag in enumerate("NFR"):
            z = np.minimum(s[:,:,3*j],s[:,:,3*j+1])
            hybrid = (z.argmin(1)==y).sum()
            with (HERE/"nested.csv").open(encoding="utf-8-sig",newline="") as f:
                hrow = next(r for r in csv.DictReader(f) if
                    (r["task"],r["budget"],r["method"])==(task,budget,tag))
            np.testing.assert_equal(hybrid,int(hrow["H"]))
        print(key, expected, "PASS", flush=True)


if __name__=="__main__":
    if len(sys.argv)!=3:
        raise SystemExit("Usage: python -B fw21/score.py INPUT_DIRECTORY INPUTS.csv")
    replay_vectors(Path(sys.argv[1]),Path(sys.argv[2]))
