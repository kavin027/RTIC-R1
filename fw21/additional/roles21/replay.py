"""Replay role-specific fixed-pair completion diagnostics. The default is read only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
T=('BANKING77','HWU64','SNIPS','QIC','Curekart','SOFMattress','MICCS')
B=('full','cap10')

def extract(private):
    out={}
    for task in T:
        for b in B:
            key=task+'-'+b
            with np.load(private/(key+'.npz')) as z:
                s=z['new'][:,:,:2]
                y=z['gold']
            assert np.isfinite(s).all()
            r=np.arange(len(y))
            other=s.copy()
            other[r,y,:]=np.inf
            a,c=other.argmin(1).T
            assert (s[:,:,0]-s[:,:,1]).min()>=-1e-12
            out[key]=np.column_stack((s[r,y],s[r,a],s[r,c],(a!=c).astype(int)))
    return out

def compile_rows(rows):
    pools={}
    pub=pd.read_csv(ROOT/'fw21'/'decisions.csv.gz')
    for task in T:
        for b in B:
            key=task+'-'+b
            v=rows[key]
            with np.load(ROOT/'search20'/'rows'/(key+'.npz')) as z:
                code=z['codes'][:,4:6].astype(int)
                gap=z['gaps'][:,4:6]
            # Nonreference minima are taken separately under both rules.
            old_margin=pub.loc[(pub.task==task)&(pub.budget==b),'R_marginT'].to_numpy()
            np.testing.assert_allclose(v[:,2]-v[:,0],old_margin,atol=1e-10,rtol=0)
            eps=v[:,0:6:2]-v[:,1:6:2]
            assert eps.min()>-1e-12
            assert (v[:,2]<=v[:,4]).all() and (v[:,5]<=v[:,3]).all()
            assert np.all((v[:,6]!=0)|((v[:,2]==v[:,4])&(v[:,3]==v[:,5])))
            assert np.all((v[:,6]==0)|((v[:,2]!=v[:,4])|(v[:,3]!=v[:,5])))
            for j,m in enumerate([v[:,2]-v[:,0],v[:,5]-v[:,1]]):
                assert np.all(np.abs(m)>1e-12)
                np.testing.assert_array_equal(m>0,code[:,j]==0)
                assert np.all(np.abs(m)+1e-12>=gap[:,j])
            np.testing.assert_array_equal((code[:,0]!=code[:,1])&(code[:,0]!=0)&(code[:,1]!=0),
                                          (v[:,6]!=0)&(code[:,0]!=0)&(code[:,1]!=0))
            pools.setdefault(('MICCS' if task=='MICCS' else 'Six',b),[]).append(np.column_stack((v,gap[:,0])))
    summary=[]
    for (name,b),pieces in pools.items():
        v=np.vstack(pieces)
        change=v[:,6]>0
        true_old=v[:,0]<v[:,2]
        true_new=v[:,1]<v[:,5]
        old=np.column_stack([true_old,~true_old,~true_old&~change])
        new=np.column_stack([true_new,~true_new&~change,~true_new])
        gap=np.minimum(v[:,0],v[:,2])
        for j,role in enumerate(['Y','U','V']):
            eps=np.maximum(0.,v[:,2*j]-v[:,2*j+1])
            entrant=~old[:,j]
            m=v[:,2*j]-gap
            can=entrant&(eps>=m)
            take=entrant&new[:,j]
            assert not np.any(take&~can)
            summary.append([name,b,role,len(v),change.sum(),np.median(v[:,7]),eps.mean(),np.percentile(eps,95),
                (eps>1e-12).sum(),entrant.sum(),np.median(m[entrant]),can.sum(),take.sum()])
    return pd.DataFrame(summary,columns='group budget role n rival_change winner_gap_med mean_e p95_e positive_e nonwinner deficit_med possible entry'.split())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--extract',type=Path,help='optional directory of local corrected arrays')
    p.add_argument('--out',type=Path,help='new extraction output directory')
    args=p.parse_args()
    if args.extract:
        if args.out is None: p.error('supply --out for extraction')
        args.out.mkdir(parents=True,exist_ok=True)
        rows=extract(args.extract)
        np.savez_compressed(args.out/'scores.npz',**rows)
        compile_rows(rows).to_csv(args.out/'summary.csv',index=False,float_format='%.12g')
    else:
        actual=compile_rows(np.load(HERE/'scores.npz'))
        pd.testing.assert_frame_equal(actual,pd.read_csv(HERE/'summary.csv'),check_exact=False,rtol=1e-9,atol=1e-14)
        print('Verified 14 panels and 12 group-by-role summaries.')
