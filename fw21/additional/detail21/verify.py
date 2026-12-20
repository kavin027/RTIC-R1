"""Public supplemental checks. Run python -B detail21/verify.py from the release."""
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import fit

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def read(name):
    return pd.read_csv(HERE/(name+'.csv'))

def verify():
    z=pd.read_csv(ROOT/'fw21'/'decisions.csv.gz')
    z=z[(z.task=='MICCS')&(z.budget=='cap10')].sort_values('position').reset_index(drop=True)
    assert len(z)==8800
    # All local decision codes in the public table have reference zero.
    t=read('intents')
    same=np.testing.assert_allclose
    n=len(z)
    for col in ['N','F']:
        for k,src in [('direct','T'),('I','I')]:
            field=k+'_'+col
            totals=z.groupby('stratum')['R_vs_'+col+'_'+src].sum()
            assert np.array_equal(t.gold,totals.index)
            assert np.array_equal(t.n,z.groupby('stratum').size())
            same(t[field],totals)
            same(t[field+'_pp'],totals.values*100/t.n)
            same(t[field+'_omit_pp'],(totals.sum()-totals.values)*100/(n-t.n))
    # Only row-wise equivalences matter for hypothetical reference changes.
    def pattern(row):
        seen={}
        return 'p0'+''.join(str(seen.setdefault(t,len(seen)+1)) if t!=0 else '0' for t in row)
    patt=pd.Series([pattern(row) for row in z[['RT','RE','NT','NE','FT','FE']].itertuples(index=False,name=None)]).value_counts().sort_index()
    assert patt.to_dict()==dict(zip(read('patterns').pattern,read('patterns').n))
    y=np.arange(17)
    eq=lambda col:(z[col].values[:,None]==y).astype(int)
    union=np.zeros(n,bool)
    for entry in read('sensitivity').itertuples():
        ref=entry.against
        score=eq('RT')-eq(ref+'T')
        if entry.contrast=='interaction':
            score+=eq(ref+'E')-eq('RE')
        if entry.contrast=='own_filling':
            score=eq('RT')-eq('RE')
        hit=score[:,0]
        sens=(score!=0).any(1)
        union |= sens
        assert entry.net==hit.sum() and entry.sensitive==sens.sum()
        assert entry.current_zero==((hit==0)&sens).sum()
        worst=np.sort(hit-score.min(1))[::-1]
        assert entry.min_adversarial_edits==np.searchsorted(worst.cumsum(),hit.sum())+1
        if ref=='N' and entry.contrast=='interaction':assert union.sum()==1557
        if ref=='N' and entry.contrast=='own_filling':assert union.sum()==1992
    dr=pd.read_csv(ROOT/'revision'/'public'/'draws.csv.gz')
    b=dr[dr.task=='MICCS'].groupby('draw')[['NE','NT','RE','RS','RT']].sum()
    same(b.RT-b.NT,[179,122,188,216,231,68])
    same(b.RT-b.NT-b.RE+b.NE,[124,89,125,145,110,15])
    same(b.RT-b.RS,[12,8,-2,-3,2,6])

    m=read('margins')
    mn=z.N_marginE
    mr=z.R_marginE
    similar=(mn>0)&(mr>0)&(abs(mn-mr)<=.1*np.maximum(mn,mr))
    assert similar.sum()==2785
    for i,j in [('N','R'),('R','N')]:
        pool=z[similar&(z[i+'_marginT']<0)&(z[j+'_marginT']>0)]
        smaller=np.minimum(pool.N_marginE,pool.R_marginE)
        k=(smaller-smaller.median()).abs().idxmin()
        assert (m.loc[m.case==k+1,'size']==len(pool)).sum()==2
    for row in m.itertuples():
        query=z.iloc[row.case-1]
        assert query.stratum==row.truth
        for suffix,key in zip(['marginE','marginT','gain_true','gain_rival'],['margin_edge','margin_face','g_true','g_rival']):
            same(getattr(row,key),query[row.selector+'_'+suffix],atol=1e-10)
    # Recover a coordinate system by factoring the vertex Gram matrix about q.
    w=read('weights')
    geom=read('geometry')
    assert len(w)==len(geom)==8
    for row,v in zip(geom.itertuples(),w.itertuples()):
        assert (row.case,row.selector,row.label,row.a,row.b,row.c)==(v.case,v.selector,v.label,v.a,v.b,v.c)
        d=np.array([row.qa,row.qb,row.qc])
        D=np.array([[0,row.ab,row.ac],[row.ab,0,row.bc],[row.ac,row.bc,0]])
        X=np.linalg.cholesky((d[:,None]+d[None,:]-D)/2)
        for filled,score,weights in [(False,v.edge,[v.e_a,v.e_b,v.e_c]),(True,v.face,[v.t_a,v.t_b,v.t_c])]:
            lam,val=fit(np.zeros(3),X,filled)
            same(lam,weights,atol=1e-9)
            same(val,score,atol=1e-9)
    for row in m.itertuples():
        cells=w[(w.case==row.case)&(w.selector==row.selector)].set_index('label')
        same(cells.loc[row.rival_edge,'edge']-cells.loc[row.truth,'edge'],row.margin_edge,atol=1e-9)
        same(cells.loc[row.rival_face,'face']-cells.loc[row.truth,'face'],row.margin_face,atol=1e-9)
    fb=read('fallback').sum(numeric_only=True)
    same(fb.iloc[:5],[329139,18248,317,250,0])
    same(fb.iloc[5:],[1,1,1,1,0,0,0,0])
    for _,df in read('angles').groupby('task'):
        assert bool(df.loc[df.far_d2.idxmax(),'far_selected'])
        assert bool(df.loc[df.angle_cos.idxmin(),'angle_selected'])
    excluded=pd.read_csv(ROOT/'revision'/'fallback'/'sensitivity.csv')
    for (ex,other),g in read('common').groupby(['omit_any','comparator']):
        r=excluded[(excluded['sample']==('exclude_any' if ex else 'full'))&(excluded.comparator==other)].iloc[0]
        for name in ['n','fixes','losses']:assert r[name]==g[name].sum()
    for name,counts in [('BANKING77',[3080,286,202,46]),('QIC',[345,101,21,56])]:
        d=read(name+'_classes')
        f=read(name+'_flows')
        same(d[['n','changes','fix','loss']].sum(),counts)
        same(f[['fix','loss']].sum(),counts[2:])
        for col in ['fix','loss']:
            same(f.groupby('truth')[col].sum().reindex(d.truth,fill_value=0).values,d[col])
    print('S5–S7: row contrasts, reference sensitivity, draw counts, median cases, weights, pooled controls and flow totals verified.')

if __name__=='__main__':
    verify()
