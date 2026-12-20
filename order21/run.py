"""Order sensitivity of sequential fitting at fixed support. Offline and read-only by default."""
import os
for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"]:
    os.environ[k]="1"
from pathlib import Path
import argparse
import hashlib
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from fw21.score import coordinate, score, read_table
if not __debug__:
    raise RuntimeError("Run without -O")


def regenerate(inputs):
    rows=[]
    diagnostics=[]
    for (task,budget),h in read_table(ROOT/"revision/public/inputs.csv").items():
        key=task+"-"+budget
        with np.load(inputs/(key+".npz"),allow_pickle=False) as z:
            x,q,c,y=arrays=[np.ascontiguousarray(z[k]) for k in ("x","q","cuts","gold")]
        for k,arr in zip(("x","q","cuts","gold"),arrays):
            if hashlib.sha256(arr.tobytes()).hexdigest()!=h[k]:
                raise ValueError(f"{key}: checksum mismatch in {k}")
        out=score(x,q,c,mic=task=="MICCS")
        v=out["vertices"].astype(np.int64)
        s=coordinate(x,q,c.astype(np.int64),v)
        np.testing.assert_allclose(s,out["scores"],atol=1.e-10,rtol=0.)
        np.testing.assert_array_equal(s.argmin(1),out["pred"])
        w=v.copy()
        complete=(v[:,:,:,1]>=0)&(v[:,:,:,2]>=0)
        w[complete]=v[complete][:,[0,2,1]]
        u=coordinate(x,q,c.astype(np.int64),w)
        for j,m in enumerate("NFR"):
            a=3*j
            e,f,t=[s[:,:,a+k] for k in range(3)]
            e2,rev,t2=[u[:,:,a+k] for k in range(3)]
            for left,right in [(e,e2),(t,t2)]:
                np.testing.assert_allclose(left,right,atol=1e-10,rtol=0.)
                np.testing.assert_array_equal(left.argmin(1),right.argmin(1))
            pred=np.stack([z.argmin(1) for z in (e,f,rev,np.minimum(e,f),np.minimum(e,rev),t)],axis=1)
            cor=(pred==y[:,None]).astype(int)
            bits=np.column_stack([cor,(pred[:,1]!=pred[:,2]).astype(int)])
            p,counts=np.unique(bits,axis=0,return_counts=True)
            meta=dict(task=task,budget=budget,method=m)
            for z,n in zip(p,counts):
                rows.append(dict(**meta,**dict(zip("E S Swap H Hswap T changed".split(),z)),count=n))
            diagnostics.append(dict(**meta,cells=e.size,complete=complete[:,:,j].sum(),
                max_E=np.abs(e-e2).max(),max_T=np.abs(t-t2).max(),changed_S_score=(np.abs(f-rev)>1.e-10).sum(),
                E_changed=(pred[:,0]!=e2.argmin(1)).sum(),T_changed=(pred[:,5]!=t2.argmin(1)).sum()))
        print(key,"order check passed",flush=True)
    return pd.DataFrame(rows),pd.DataFrame(diagnostics)


def summary(patterns):
    out=[]
    ref=pd.read_csv(ROOT/"fw21/nested.csv").set_index(["task","budget","method"])
    for (t,b,m),z in ref.iterrows():
        df=patterns.loc[((patterns.task==t) if t!="Six" else (patterns.task!="MICCS"))&
                        (patterns.budget==b)&(patterns.method==m)]
        v=df["count"]
        counts={k:int(df[k]@v) for k in "E S Swap H Hswap T changed".split()}
        assert v.sum()==z.n and all(counts[k]==z[k] for k in ["E","S","H","T"])
        for k in ["Swap","H","Hswap"]:
            d=df[k]-df.S
            counts[k+"_fix"]=v[d>0].sum()
            counts[k+"_loss"]=v[d<0].sum()
        out.append(dict(task=t,budget=b,method=m,n=z.n,**counts))
    return pd.DataFrame(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--inputs",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.inputs:
        p,g=regenerate(args.inputs)
    else:
        p,g=[pd.read_csv(HERE/(k+".csv")) for k in ("patterns","invariance")]
    assert len(g)==42 and g.cells.sum()==3*957478
    assert (g[["max_E","max_T"]].to_numpy()<=1e-10).all()
    assert (g[["E_changed","T_changed"]].to_numpy()==0).all()
    s=summary(p)
    for name,df in [("patterns",p),("invariance",g),("summary",s)]:
        if args.output:
            args.output.mkdir(parents=True,exist_ok=True)
            df.to_csv(args.output/(name+".csv"),index=False)
        else:
            pd.testing.assert_frame_equal(df,pd.read_csv(HERE/(name+".csv")),check_dtype=False,atol=1e-12)
    print(s[s.task.isin(["Six","MICCS"])].to_string(index=False))
    print("Max E,T discrepancy",g.max_E.max(),g.max_T.max())
