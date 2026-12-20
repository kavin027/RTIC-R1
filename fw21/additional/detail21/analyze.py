"""Supplementary analyses. Use authorized arrays for geometry, published labels for counts."""
import argparse, sys, itertools
from pathlib import Path
import numpy as np
import pandas as pd

def dump(df, name):
    df.to_csv(out/(name+'.csv'),index=False,float_format='%.10g')

def summarize(d):
    for ref in ['N','F']:
        for mode in ['T','E']:
            d[ref+mode+'D']=(d.RT==d.gold).astype(int)-(d[ref+'T']==d.gold).astype(int) if mode=='T' else (d.RE==d.gold).astype(int)-(d[ref+'E']==d.gold).astype(int)
        d[ref+'I']=d[ref+'TD']-d[ref+'ED']
        assert (d[ref+'I']==d['R_vs_'+ref+'_I']).all()
    t=d.groupby('gold').agg(n=('gold','size'),direct_N=('NTD','sum'),I_N=('NI','sum'),direct_F=('FTD','sum'),I_F=('FI','sum'))
    for v in ['direct_N','I_N','direct_F','I_F']:
        t[v+'_pp']=t[v]*100/t.n
        t[v+'_omit_pp']=(t[v].sum()-t[v])*100/(len(d)-t.n)
    dump(t.reset_index(),'intents')
    idx=np.arange(17)
    eq=lambda col: (d[col].to_numpy()[:,None]==idx).astype(int)
    # Equality classes retain no class IDs or row identifiers.
    def pattern(z):
        seen={}
        return 'p'+''.join(str(seen.setdefault(t,len(seen))) for t in z)
    groups=pd.Series([pattern(row) for row in d[['gold','RT','RE','NT','NE','FT','FE']].itertuples(index=False,name=None)]).value_counts().sort_index()
    dump(groups.rename_axis('pattern').reset_index(name='n'),'patterns')
    rows=[]
    all_obs=np.zeros(len(d),bool)
    for j in ['N','F']:
        a=eq('RT')-eq(j+'T')
        b=a-eq('RE')+eq(j+'E')
        for contrast,q in [('direct',a),('interaction',b),('own_filling',eq('RT')-eq('RE'))]:
            c=q[np.arange(len(d)),d.gold]
            lo=q.min(axis=1)
            sensitive=(q!=0).any(axis=1)
            worst=(c-lo)
            k=np.searchsorted(np.cumsum(np.sort(worst)[::-1]),c.sum())+1
            rows.append([j,contrast,c.sum(),sensitive.sum(),((c==0)&sensitive).sum(),k])
            all_obs|=sensitive
        print('audit union direct+I',j,((a!=0)|(b!=0)).any(1).sum(),'all so far incl filling',all_obs.sum())
    dump(pd.DataFrame(rows,columns=['against','contrast','net','sensitive','current_zero','min_adversarial_edits']),'sensitivity')

def fit(q, X, filled):
    best=float('inf')
    for k in range(1,3+filled):
        for sel in itertools.combinations(range(3),k):
            a=X[sel[0]]
            b=np.linalg.lstsq((X[list(sel[1:])]-a).T,q-a,rcond=None)[0]
            w=np.zeros(3)
            w[list(sel)]=np.r_[1-b.sum(),b]
            if w.min()<-1e-12: continue
            dist=np.sum((q-w@X)**2)
            if dist<best:best,weights=dist,w
    return weights,best

def extract(d,cache,org):
    s=cache['scores']; y=d.gold.values; i=np.arange(len(d))
    assert np.array_equal(y,org['gold']) and np.array_equal(y,cache['gold'])
    assert np.array_equal(s.argmin(1),cache['pred'])
    ref=s[i,y].copy()
    s[i,y]=np.inf
    rivals=s.argmin(1)
    m=s.min(1)-ref
    near=(m[:,0]>0)&(m[:,6]>0)&(abs(m[:,0]-m[:,6])<=.1*np.maximum(m[:,0],m[:,6]))
    print('near margins',near.sum())
    verts=cache['vertices']
    x=org['x']; q=org['q']
    results=[]; fitrows=[]; triples=[]
    for a,b in [(2,8),(8,2)]:
        pool=np.flatnonzero(near & (m[:,a]<0) & (m[:,b]>0))
        sm=np.minimum(m[pool,0],m[pool,6])
        j=pool[np.argmin(abs(sm-np.median(sm)))]
        print('median case',len(pool),j+1)
        for code,u in [('N',0),('R',6)]:
            v=u+2
            g=ref[j,u]-ref[j,v]
            gr=s[j,:,u].min()-s[j,:,v].min()
            assert abs(m[j,u]+g-gr-m[j,v])<1e-10
            results.append([j+1,code,len(pool),y[j],rivals[j,u],rivals[j,v],m[j,u],g,gr,m[j,v]])
            for c in dict.fromkeys([y[j],rivals[j,u],rivals[j,v]]):
                vv=verts[j,c,u//3].astype(int)
                X=x[org['cuts'][c]+vv]
                a0,b0,c0=X
                triples.append([j+1,code,c,*vv,*[np.sum((u-vv0)**2) for u,vv0 in itertools.combinations([q[j],a0,b0,c0],2)]])
                we,e=fit(q[j],X,False)
                wt,t=fit(q[j],X,True)
                assert abs(e-(ref[j,u] if c==y[j] else s[j,c,u]))<1e-10
                assert abs(t-(ref[j,v] if c==y[j] else s[j,c,v]))<1e-10
                fitrows.append([j+1,code,c,*vv,*we,*wt,e,t])
    pd.DataFrame(triples,columns='case selector label a b c qa qb qc ab ac bc'.split()).to_csv(out/'geometry.csv',index=False,float_format='%.17g')
    dump(pd.DataFrame(results,columns='case selector size truth rival_edge rival_face margin_edge g_true g_rival margin_face'.split()),'margins')
    dump(pd.DataFrame(fitrows,columns='case selector label a b c e_a e_b e_c t_a t_b t_c edge face'.split()),'weights')

def flows(d,task,cache,org):
    y=org['gold']; x=org['x']; cuts=org['cuts']; q=org['q'];i=np.arange(len(y))
    assert (y==d.gold.values).all()
    centers=np.vstack([x[a:b].mean(0) for a,b in zip(cuts,cuts[1:])])
    centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    u=(q@centers.T).argmax(1)
    v=d.RT.values
    vt=cache['vertices'][i,y,2]
    a=x[cuts[y]+vt[:,0]]; b=x[cuts[y]+vt[:,1]]
    assert (vt[:,:2]>=0).all()
    coef=np.clip(((q-a)*(b-a)).sum(1)/np.maximum(1e-15,((b-a)**2).sum(1)),0,1)
    gain=np.sum((q-a)**2,1)-np.sum((q-a-coef[:,None]*(b-a))**2,1)
    rec=pd.DataFrame({'truth':y,'mean':u,'R':v,'change':u!=v,'fix':(u!=y)&(v==y),'loss':(u==y)&(v!=y),'gain':gain})
    g=rec.groupby('truth').agg(n=('truth','size'),changes=('change','sum'),fix=('fix','sum'),loss=('loss','sum'),median_gain=('gain','median'))
    g['registered']=np.diff(cuts)
    dump(g.reset_index(),task+'_classes')
    rec['wrong']=np.where(rec.fix,u,v)
    flow=rec[rec.fix|rec.loss].groupby(['truth','wrong']).agg(fix=('fix','sum'),loss=('loss','sum'),median_gain=('gain','median')).reset_index()
    flow['changes']=flow.fix+flow.loss
    dump(flow.sort_values(['changes','truth','wrong'],ascending=[False,True,True]),task+'_flows')
    print(task,'mean,RT,changes,fix,loss',sum(u==y),sum(v==y),sum(u!=v),sum(rec.fix),sum(rec.loss))

def partners(private,root):
    sys.path.insert(0,str(root/'revision'/'fallback'))
    import replay
    rows=[]; comp=[]; examples=[]
    for task in ['BANKING77','HWU64','SNIPS','QIC','Curekart','SOFMattress']:
        f=np.load(private/(task+'-full.npz')); x=f['x']; q=f['q']; cuts=f['cuts']; y=f['gold']
        e=replay.replay(x,cuts,q)
        j=e['second']; ok=j[:,:,0]>=0
        k=(j[:,:,1]!=j[:,:,3])&ok
        fb=e['fallback']
        exposed=e['exposed']
        rows.append([task,ok.sum(),k.sum(),fb.sum(),fb.any(1).sum(),fb[np.arange(len(q)),y].sum(),*(exposed[:,0,:].sum(0)),*(exposed[:,1,:].sum(0))])
        if k.any():
            row,c=np.argwhere(k)[0]
            i=e['anchor'][row,c]; z=x[cuts[c]:cuts[c+1]]
            for h in replay.pool(2-2*(z@q[row]))[1:]:
                a=z[i]-q[row]; b=z[h]-q[row]; cos=a@b/(np.linalg.norm(a)*np.linalg.norm(b))
                examples.append([task,row+1,c,i,h,np.sum((a-b)**2),cos,h==j[row,c,1],h==j[row,c,3],e['common'][row,c]])
        hit=e['scores'].argmin(1)==y[:,None]
        for omit in [False,True]:
            good=(~fb.any(1)) if omit else np.ones(len(q),bool)
            for m in [0,1,3]:
                comp.append([task,int(omit),replay.METHODS[m],good.sum(),(good&hit[:,2]&~hit[:,m]).sum(),(good&~hit[:,2]&hit[:,m]).sum()])
    dump(pd.DataFrame(rows,columns='task visits disagree events any_class reference win_N win_W win_J win_A second_N second_W second_J second_A'.split()),'fallback')
    dump(pd.DataFrame(comp,columns='task omit_any comparator n fixes losses'.split()),'common')
    dump(pd.DataFrame(examples,columns='task order label anchor candidate far_d2 angle_cos far_selected angle_selected shared_third'.split()),'angles')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('decisions',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--cross',type=Path)
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--fallback',action='store_true')
    a=parser.parse_args()
    out=a.out;out.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv(a.decisions)
    d=df[(df.task=='MICCS')&(df.budget=='cap10')].sort_values('order').copy()
    assert len(d)==8800
    summarize(d)
    if a.cross and a.inputs:
        extract(d,np.load(a.cross/'MICCS-cap10.npz'),np.load(a.inputs/'MICCS-cap10.npz'))
        for name in ['QIC','BANKING77']:
            sub=df[(df.task==name)&(df.budget=='full')].sort_values('order')
            flows(sub,name,np.load(a.cross/(name+'-full.npz')),np.load(a.inputs/(name+'-full.npz')))
    if a.fallback: partners(a.inputs,Path(__file__).resolve().parents[1])
