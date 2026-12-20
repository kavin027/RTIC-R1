"""Paired post hoc exposure audit. With no argument it checks frozen observations."""
import sys, hashlib, csv
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
r=here.parent
sys.path.insert(0,str(r/'binding17'))
from permutation import cycle, generators, support_key, lock
lock()
build=len(sys.argv)>1
if build:second={}
else:second=np.load(here/'runner.npz',allow_pickle=False)
records=[]
for p,h in enumerate(csv.DictReader((r/'revision/public/inputs.csv').open())):
    task,b=h['task'],h['budget']
    key=task+'-'+b
    z=np.load(r/'binding17/rows'/(key+'.npz'),allow_pickle=False)
    base=z['base'][[1,3]].astype(int)
    n=base.shape[1]
    if build:
        scores=np.load(Path(sys.argv[1])/(key+'.npz'))['scores'][:,:,[2,8]]
        rank=np.argsort(scores,axis=1,kind='stable')
        assert np.array_equal(rank[:,0].T,base)
        second[key]=rank[:,1].T.astype(np.uint8)
    assert (second[key]!=base).all()
    g=z['gold']
    changes=(base==g).astype(int)[:,None,:]-(z['pred'][[1,3]]==g)
    e=np.zeros((2,*changes.shape),bool)
    streams=generators(p,0)
    dg=hashlib.sha256()
    for c,(N,R) in enumerate(z['support']):
        d,_=cycle(N[:,0],streams)
        dg.update(d.tobytes())
        for i,v in enumerate([N,R]):
            vk=support_key(v)
            for j,k in enumerate([base,second[key]]):
                ids=np.flatnonzero(k[i]==c)
                e[j,i][:,ids]=vk[d[:,ids]]!=vk[ids]
    assert dg.hexdigest()==z['donor_sha'][0]
    np.testing.assert_array_equal(e[0].sum(2),z['exposed'][:2])
    for code,mask in enumerate([e[0,0]*1+2*e[0,1]==j for j in range(4)]):
        a,b0=changes[:,mask].sum(1)
        records.append([task,b,code,int(mask.sum()),int(a),int(b0),int(b0-a),int((e[1,0]&mask).sum()),int((e[1,1]&mask).sum()),int((e[1].any(0)&mask).sum())])
df=pd.DataFrame(records,columns='task budget group exposures netN netR extra runnerN runnerR runnerAny'.split())
six=df[df.task!='MICCS'].groupby(['budget','group'],as_index=False).sum(numeric_only=True)
six.insert(0,'task','Six')
df=pd.concat((df,six),ignore_index=True)
if build:
    np.savez_compressed(here/'runner.npz',**second)
    df.to_csv(here/'exposure.csv',index=False)
pd.testing.assert_frame_equal(df,pd.read_csv(here/'exposure.csv'))
print(df[df.task.isin(['Six','MICCS'])].to_string(index=False))
print("PASS: 14 panels, 100 cycles each, every exposure count and donor hash.")
