"""Score ordered unit vectors. Coordinates resolve numerically guarded faces."""
import numpy as np, sys
from pathlib import Path
U=Path(__file__).resolve().parent
sys.path.insert(0,str(U.parents[1]/'cross/public'))
from readouts import njit,segment,face,top,guarded,coordinate_scores,GUARD
@njit
def scan(d,L,mode,K,cert,x=None,q=None):
    # 0 nearest, 1 spread, 2 conditional, 3 FW, 4 continued Seq
    n=len(d);m=min(n,K)
    if n==1:return d[0],d[0],d[0],0.,1
    a=d.argmin()
    pool=np.arange(n)
    if m<n or mode==0:
        m=min(n,K)
        pool=np.zeros(m,np.int64);ds=np.full(m,np.inf)
        for r in range(n):top(r,d[r],pool,ds)
    best=np.inf;b=-1
    for i in pool:
        if i==a:continue
        z=d[i] if mode==0 else -L[a,i] if mode==1 else segment(d[a],d[i],L[a,i])[0]
        if z<best or (z==best and i<b):best=z;b=i
    R,t=segment(d[a],d[b],L[a,b])
    if n==2:return R,R,R,0.,1+int(t>0. and t<1.)
    first=second=0.;idx=-1
    c=-1;best=np.inf;Z=0.;s=0.
    for i in pool:
        if i==a or i==b:continue
        A=L[a,b];B=L[a,i];C=L[b,i]
        D=(1-t)*B+t*C-t*(1-t)*A
        J,v=segment(R,d[i],D)
        z=d[i] if mode==0 else -min(B,C) if mode==1 else J
        if z<best or (z==best and i<c):best=z;c=i;Z=J;s=v
        if cert:
            det=A*B-.25*(A+B-C)**2
            h=.5*(R+D-d[i])
            U=max(0.,R)
            if D>GUARD and not guarded(A,B,C):
                m2=det/A
                val=0. if h<=0. else h*h/m2 if h<m2 else 2*h-m2
                U=min(U,max(0.,val)+1.e-10)
            if U>first:second=first;first=U;idx=i
            elif U>second:second=U
    # The two largest candidate bounds exclude c. Its score must therefore
    # resolve the filled face itself, even in a class with exactly three rows.
    fragile=guarded(L[a,b],L[a,c],L[b,c])
    if fragile and x is not None and q is not None:
        B,Z,T=coordinate_scores(x,q,a,b,c)
    else:
        B=min(R,segment(d[a],d[c],L[a,c])[0],segment(d[b],d[c],L[b,c])[0])
        T=min(R,face(d,L,a,b,c))
    cap=max(0.,(second if c==idx else first)-(R-T)) if cert else 0.
    if cert and fragile and (x is None or q is None):
        cap=np.inf
    return B,Z,T,cap,1+int(t>0 and t<1)+int(s>0 and s<1)
@njit
def pool_scores(ds,L,x=None,q=None):
    out=np.empty((len(ds),4,4))
    for r in range(len(ds)):
        for i,k in enumerate((3,4,6,10)):
            b,z,t,_,_=scan(ds[r],L,1,k,False,x,None if q is None else q[r])
            e,seq,f,_,_=scan(ds[r],L,2,k,False,x,None if q is None else q[r])
            out[r,i,0]=b;out[r,i,1]=t;out[r,i,2]=e;out[r,i,3]=f
    return out
@njit
def four(ds,L,x=None,q=None):
    out=np.empty((len(ds),6))
    for r in range(len(ds)):
        d=ds[r]
        b,z,t,_,_=scan(d,L,0,3,False,x,None if q is None else q[r])
        e,seq,f,_,_=scan(d,L,2,len(d),False,x,None if q is None else q[r])
        out[r,0]=b;out[r,1]=z;out[r,2]=t;out[r,3]=e;out[r,4]=seq;out[r,5]=f
    return out
def sixcells(x,q,cuts):
    s=np.empty((len(q),len(cuts)-1,6))
    for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
        v=x[a:b];L=np.maximum(0.,2-2*v@v.T);np.fill_diagonal(L,0.)
        s[:,j]=four(2.-2.*(q@v.T),L,v,q)
    return s
def prep(x,cuts):
    L=[];off=[0]
    for a,b in zip(cuts,cuts[1:]):
        v=x[a:b];g=np.maximum(0.,2.-2.*(v@v.T));np.fill_diagonal(g,0.)
        L.append(g.ravel());off.append(off[-1]+g.size)
    return np.array(off),np.concatenate(L)
@njit
def iterations(d,L,fw):
    i=d.argmin();h=d[i];n=len(d);size=1;used=np.zeros(n,np.bool_);used[i]=True
    ell=L[i].copy()
    for _ in range(2 if fw else min(7,n-1)):
        b=-1;best=np.inf
        for j in range(n):
            if not fw and used[j]:continue
            val=d[j]-ell[j] if fw else segment(h,d[j],ell[j])[0]
            if val<best:best=val;b=j
        s,t=segment(h,d[b],ell[b])
        if t<=0.:break
        r=ell[b]
        for j in range(n):ell[j]=(1.-t)*ell[j]+t*L[b,j]-t*(1.-t)*r
        if t>=1.:used[:]=False
        used[b]=True;h=s
    return h
@njit
def route(d,cuts,off,pairs,mode,x=None,q=None):
    nclass=len(cuts)-1
    costs=np.empty(nclass);bounds=np.zeros(nclass)
    if mode==6:
        votes=np.zeros(nclass);ids=np.zeros(11,np.int64);vs=np.full(11,np.inf)
        for j in range(len(d)):top(j,d[j],ids,vs)
        for i in ids:votes[np.searchsorted(cuts[1:],i,side='right')]+=np.exp(-(d[i]-vs[0])/.06)
        return votes.argmax(),0.
    for c in range(nclass):
        a=cuts[c];n=cuts[c+1]-a;D=d[a:a+n];L=pairs[off[c]:off[c+1]].reshape(n,n)
        if mode in (4,5):
            costs[c]=iterations(D,L,mode==4)
        else:
            E,S,T,cap,_=scan(D,L,1 if mode==3 else 2,6 if mode==3 else n,mode==2,
                             None if x is None else x[a:a+n],q)
            costs[c]=S if mode==1 else T
            bounds[c]=cap
    r=costs.argmin()
    gap=np.inf
    for i in range(nclass):
        # An unresolved winning face is also unsafe, even if every rival
        # has a finite bound. Fail closed on either side of the comparison.
        if not np.isfinite(bounds[i]) or not np.isfinite(costs[i]):
            return r,-np.inf
        if i!=r:gap=min(gap,costs[i]-bounds[i]-costs[r])
    return r,gap
def predict(x,q,cuts):
    off,L=prep(x,cuts);D=2.-2.*(q@x.T)
    centers=np.array([x[a:b].mean(0) for a,b in zip(cuts,cuts[1:])])
    centers/=np.linalg.norm(centers,axis=1)[:,None]
    mu=(q@centers.T).argmax(1)
    out=np.full((len(q),9),-1,dtype=int);gaps=np.empty(len(q))
    pools=np.empty((len(q),len(cuts)-1,4,4))
    for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
        pools[:,j]=pool_scores(np.ascontiguousarray(D[:,a:b]),L[off[j]:off[j+1]].reshape(b-a,b-a),x[a:b],q)
    out[:,7]=mu
    for i,d in enumerate(D):
        for mode in range(7):

            out[i,mode],gap=route(d,cuts,off,L,mode,x,q[i])
            if mode==2:gaps[i]=gap
    out[:,8]=pools[:,:,0,1].argmin(axis=1)
    return pools.argmin(axis=1),out,gaps
if __name__=='__main__':
    z=np.load(sys.argv[1]);a,b,g=predict(z['x'],z['q'],z['cuts'])
    np.savez_compressed(sys.argv[2],pool=a,pred=b,gaps=g)
