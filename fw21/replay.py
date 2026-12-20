"""Regenerate paired summaries from joint correctness counts, no request data."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
names = "NE NS NT FE FS FT RE RS RT".split()
M = 10000
if not __debug__:
    raise RuntimeError("Run without -O to enable checks")


def load(name):
    return pd.read_csv(HERE/(name+".csv"), float_precision="round_trip")


def ci(v):
    return np.nanpercentile(v,[2.5,97.5])



def features(c):
    a=c[:,:9]
    extra=[]
    for i in [0,3]:
        share=a[:,6]*a[:,i]
        all3=share*a[:,3-i]
        for g in (share,all3):
            extra.extend([g,g*(1-a[:,i+2]),g*(1-a[:,8])])
    return np.column_stack((a,*extra))
def resample(df,rng):
    y=df.gold.to_numpy();p=df[names].to_numpy()
    a=(p==y[:,None]).astype(int);s=features(a)
    labs=np.unique(y)
    z=np.zeros((M,21));mr=np.zeros((M,9))
    for l in labs:
        u,counts=np.unique(a[y==l],axis=0,return_counts=True)
        sz=counts.sum()
        w=rng.multinomial(sz,counts/sz,size=M).astype(float)@features(u).astype(float)
        z+=w;mr+=w[:,:9]/sz/len(labs)
    return z,100*mr,100*np.mean([a[y==l].mean(0) for l in labs],axis=0)
def report(df,cat,bu,samples,out):
    cells,pairs,effects,protects,strata=out.values()
    n=len(df);y=df.gold.to_numpy();p=df[names].to_numpy()
    a=(p==y[:,None]).astype(int)
    assert np.all(df.budget==bu)
    z=sum(s[0] for s in samples)
    mb=np.mean([s[1] for s in samples],axis=0)
    mr=np.mean([s[2] for s in samples],axis=0)
    start=dict(task=cat,budget=bu,n=n)
    for i,method in enumerate(names):
        cells.append(dict(**start,method=method,correct=a[:,i].sum(),accuracy=100*a[:,i].mean(),macro=mr[i]))
    for j in range(9):
        for k in range(j):
            diff=a[:,j]-a[:,k]
            changed=p[:,j]!=p[:,k]
            lo,hi=ci((z[:,j]-z[:,k])*100/n)
            lm,hm=ci(mb[:,j]-mb[:,k])
            pairs.append(dict(**start,to=names[j],ref=names[k],fix=(diff>0).sum(),loss=(diff<0).sum(),
                    wrong_switch=((diff==0)&changed).sum(),same=(~changed).sum(),net=diff.sum(),pp=diff.mean()*100,
                    lo=lo,hi=hi,mr_pp=mr[j]-mr[k],mr_lo=lm,mr_hi=hm))
    for k,(i,X) in enumerate([(0,'N'),(3,'F')]):
        coef=np.eye(9,dtype=int)
        b=coef[6]-coef[i];s=coef[7]-coef[i+1];t=coef[8]-coef[i+2]
        refchg=a[:,i+2]-a[:,i];rchg=a[:,8]-a[:,6]
        fixgain=int((rchg==1).sum()-(refchg==1).sum());lossred=int((refchg==-1).sum()-(rchg==-1).sum())
        assert fixgain+lossred==(a@(t-b)).sum()
        for test,c in [('E',b),('S',s),('T',t),('I',t-b),('I_seq',s-b),('I_refit',t-s)]:
            r=a@c;lo,hi=ci((z[:,:9]@c)*100/n);lm,hm=ci(mb@c)
            effects.append(dict(**start,other=X,test=test,units=r.sum(),pp=100*r.mean(),lo=lo,hi=hi,mr_pp=mr@c,mr_lo=lm,mr_hi=hm,
                        n_pos=(r>0).sum(),n_neg=(r<0).sum(),more_fixes=fixgain if test=='I' else np.nan,fewer_losses=lossred if test=='I' else np.nan))
        for j,group in enumerate(['both','all3']):
            g=9+6*k+3*j
            keep=(a[:,6]&a[:,i]).astype(bool)
            if j:keep&=a[:,3-i].astype(bool)
            den=keep.sum()
            V=a[keep,8]-a[keep,i+2]
            sim=(z[:,g+1]-z[:,g+2])*100/np.where(z[:,g]>0,z[:,g],np.nan)
            lo,hi=ci(sim)
            protects.append(dict(**start,other=X,group=group,den=den,loss_other=den-a[keep,i+2].sum(),loss_R=den-a[keep,8].sum(),
                 only_other=(V==1).sum(),only_R=(V==-1).sum(),both_lost=((a[keep,8]+a[keep,i+2])==0).sum(),saved=V.sum(),pp=V.mean()*100,lo=lo,hi=hi,draws=np.isfinite(sim).sum()))
        for x1 in [0,1]:
            for x2 in [0,1]:
                mask=(a[:,i]==x1)&(a[:,6]==x2)
                strata.append(dict(**start,other=X,E_other=x1,E_R=x2,requests=mask.sum(),fill_other=refchg[mask].sum(),fill_R=rchg[mask].sum(),I=(rchg-refchg)[mask].sum()))

def check(name, actual, skip=()):
    expected=load(name)
    if skip:
        expected=expected.drop(columns=list(skip))
    computed=pd.DataFrame(actual)[expected.columns]
    pd.testing.assert_frame_equal(computed,expected,atol=1e-8,rtol=0.,check_dtype=False)


def verify(rows=None):
    """If anonymous rows are supplied, verify agreements on wrong labels as well."""
    grouped=rows is None
    patterns=load("patterns")
    assert (patterns["count"]>0).all() and patterns[names].isin([0,1]).all().all()
    if grouped:
        # A common error token suffices for correctness-only contrasts.
        rows=patterns.loc[patterns.index.repeat(patterns["count"])].reset_index(drop=True)
        rows[names]=1-rows[names]
    else:
        bits=rows[["task","budget","stratum"]].copy()
        bits[names]=rows[names].eq(0).astype(int)
        counts=bits.groupby(list(bits),sort=False).size().rename("count").reset_index()
        pd.testing.assert_frame_equal(counts,patterns)
    assert len(rows)==28442
    assert (load("independent")[["above_1e_minus_10","coordinate_argmin_vs_pred","protection_discrepancies"]]==0).all().all()
    assert (load("history")[["NR_mismatch","FW3_mismatch"]]==0).all().all()
    assert load("geometry").cells.sum()==957478
    rng=np.random.default_rng(20261221)
    out={k:[] for k in ["cells","pairs","effects","protect","strata"]}
    six={"full":[],"cap10":[]}
    pooled={"full":[],"cap10":[]}
    per_class=[]
    for (task,budget),df in rows.groupby(["task","budget"],sort=False):
        df=df.copy()
        df["gold"]=df.stratum
        for col in names:
            df[col]=np.where(df[col]==0,df.gold,-df[col])
        sample=resample(df,rng)
        report(df,task,budget,[sample],out)
        if task!="MICCS":
            six[budget].append(df)
            pooled[budget].append(sample)
        for s,b in df.groupby("stratum",sort=True):
            good=(b[names].values==s).astype(int)
            v=dict(task=task,budget=budget,reference=s,n=len(b),**dict(zip(names,good.sum(0))))
            for j,x in [(0,"N"),(3,"F")]:
                delta=good[:,8]-good[:,j+2]
                v["R_vs_"+x+"_T"]=delta.sum()
                v["R_vs_"+x+"_I"]=(delta-good[:,6]+good[:,j]).sum()
                v["R_vs_"+x+"_protection"]=(delta*good[:,6]*good[:,j]).sum()
            per_class.append(v)
    for budget in six:
        assert len(six[budget])==6
        report(pd.concat(six[budget]),"Six",budget,pooled[budget],out)
    check("intents",per_class)
    for name,data in out.items():
        skip=["same","wrong_switch"] if name=="pairs" and grouped else []
        check(name,data,skip)
    print("PASS: 144 cells, 576 paired contrasts, 192 selector effects, 64 risk contrasts, "
          "per-intent counts and edge strata. Paired intervals recomputed from 10,000 draws.")
    if grouped:
        print("Aggregate mode checks correctness differences only. Wrong-label identity requires row replay.")
    s=load("cells").query("task in ['Six','MICCS']")
    print(s.pivot(index=["task","budget"],columns="method",values="correct")[names].to_string())


if __name__=="__main__":
    verify()
