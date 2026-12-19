try:
    from numba import njit
except ImportError:
    def njit(fn):
        return fn

import numpy as np

# Empirical binary64 guards on unit vectors, not roundoff bounds. The ratio
# det(G)/trace(G)^2 also detects thin faces with long sides.
GUARD=1.e-12
REL_GUARD=1.e-8
THIN=1.e-4
EPS=np.finfo(np.float64).eps

@njit
def guarded(A,B,C):
    cross=.5*(A+B-C)
    return min(A,B,C)<=GUARD or A*B-cross*cross<=max(GUARD,REL_GUARD*(A+B)**2)

@njit
def _inner(x,y):
    total=0.
    for i in range(len(x)):
        total+=x[i]*y[i]
    return total

@njit
def _edge_residual(r,u):
    # r=q-a, u=b-a. Evaluate a feasible residual instead of subtracting gains.
    A=_inner(u,u)
    t=min(1.,max(0.,_inner(r,u)/A)) if A>0. else 0.
    return r-t*u,t

@njit
def coordinate_scores(x,q,i,j,k):
    """Edge, sequential and filled scores on one fixed ordered triple."""
    r=q-x[i]
    u=x[j]-x[i]
    v=x[k]-x[i]
    ab,t=_edge_residual(r,u)
    av,_=_edge_residual(r,v)
    bv,_=_edge_residual(q-x[j],x[k]-x[j])
    seq,_=_edge_residual(ab,v-t*u)
    E=min(_inner(ab,ab),_inner(av,av),_inner(bv,bv))
    S=_inner(seq,seq)
    T=min(E,S)
    # QR on the displacement vectors. Reorthogonalize the second direction,
    # so a small altitude need not be recovered by subtracting Gram products.
    A=_inner(u,u)
    if A>0.:
        alpha=_inner(u,v)/A
        n=v-alpha*u
        fix=_inner(u,n)/A
        n-=fix*u
        alpha+=fix
        m=_inner(n,n)
        trace=A+_inner(v,v)
        if min(A,m)>(len(q)*EPS)**2*trace:
            w=_inner(n,r)/m
            z=_inner(u,r)/A-alpha*w
            if w>=0. and z>=0. and w+z<=1.:
                residual=r-z*u-w*v
                T=min(T,_inner(residual,residual))
    return E,S,T

@njit
def segment(x,y,l):
    t=min(1.,max(0.,(x-y+l)/(2*l))) if l>1e-15 else 0.
    return (1-t)*x+t*y-t*(1-t)*l,t
@njit
def face(b,L,i,j,k,X=None,q=None):
    x,y,z=b[i],b[j],b[k];u,v,bc=L[i,j],L[i,k],L[j,k]
    if X is not None and q is not None and guarded(u,v,bc):
        return coordinate_scores(X,q,i,j,k)[2]
    best=min(segment(x,y,u)[0],segment(x,z,v)[0],segment(y,z,bc)[0])
    cross=(u+v-bc)/2.;det=u*v-cross*cross
    # Distance-only callers can still resolve small well-shaped faces.
    # They may not certify a guarded selection without its coordinates.
    if det>64.*EPS*(u+v)**2:
        h=(x-y+u)/2.;g=(x-z+v)/2.
        a=(v*h-cross*g)/det;w=(u*g-cross*h)/det
        if a>=0. and w>=0. and a+w<=1.:
            value=x-a*h-w*g
            if det<=THIN*(u+v)**2:
                # The reduced expression assumes exact normal equations.
                # Evaluate the feasible quadratic when the weights are
                # sensitive, so their first-order errors cancel.
                p=1.-a-w
                value=p*x+a*y+w*z-p*a*u-p*w*v-a*w*bc
            best=min(best,value)
    return best
@njit
def top(idx,val,ids,vs):
    for k in range(len(ids)):
        if val<vs[k]:
            for j in range(len(ids)-1,k,-1):ids[j]=ids[j-1];vs[j]=vs[j-1]
            ids[k]=idx;vs[k]=val
            break
# Mode 0 = nearest remaining, 1 = maximin spread, 2 = residual.
# Additional controls 3 nearest-three hull, 4 unrestricted R1, 5 restricted
# sequential, 6 six-pool best triangle, 7 nearest-three sequential.
NAMES=['Nearest','Spread','Residual','Near3','R1','Seq6pool','PoolExact','NearSeq']
@njit
def choose(d,L,mode,K=6,x=None,q=None):
    n=len(d)
    size=min(n,K)
    if mode==4:
        idx=np.arange(n)
        size=n
        i=d.argmin()
    else:
        idx=np.zeros(size,np.int64)
        vals=np.full(size,np.inf)
        for p in range(n):top(p,d[p],idx,vals)
        i=idx[0]
    if n==1:return d[i],i,-1,-1
    if mode==3:return face(d,L,i,idx[1],idx[min(n-1,2)],x,q),i,idx[1],idx[min(n-1,2)]
    if mode==6 and n>=3:
        low=np.inf
        ii=jj=kk=-1
        for a in range(size-2):
            for b in range(a+1,size-1):
                for c in range(b+1,size):
                    value=face(d,L,idx[a],idx[b],idx[c],x,q)
                    if value<low:low,ii,jj,kk=value,idx[a],idx[b],idx[c]
        return low,ii,jj,kk
    j=-1;edge=np.inf;t=0.
    for p in range(size):
        h=idx[p]
        if h==i:continue
        v,u=segment(d[i],d[h],L[i,h])
        if v<edge or (v==edge and h<j):edge,j,t=v,h,u
        if mode==7:break
    if n==2:return edge,i,j,-1
    k=-1;best=np.inf;cross=t*(1-t)*L[i,j]
    for p in range(size):
        h=idx[p]
        if h==i or h==j:continue
        if mode==0:v=d[h]
        elif mode==1:v=-min(L[i,h],L[j,h])
        else:
            ell=(1-t)*L[i,h]+t*L[j,h]-cross
            v,_=segment(edge,d[h],ell)
        if v<best or (v==best and h<k):best,k=v,h
        if mode==7:break
    if x is not None and q is not None and guarded(L[i,j],L[i,k],L[j,k]):
        _,S,T=coordinate_scores(x,q,i,j,k)
        return (S if mode==5 or mode==7 else T),i,j,k
    if mode==5 or mode==7:return best,i,j,k
    return min(edge,face(d,L,i,j,k)),i,j,k

@njit
def classify(ds,cuts,offs,L,h,x=None,q=None):
    winner=0;best=np.inf
    for c in range(len(cuts)-1):
        a,b=cuts[c],cuts[c+1];n=b-a
        s=choose(ds[a:b],L[offs[c]:offs[c+1]].reshape(n,n),h,6,
                 None if x is None else x[a:b],q)[0]
        if s<best:best=s;winner=c
    return winner

@njit
def score_class(ds,L,x=None,q=None):
    z=np.empty((len(ds),8));k=np.empty((len(ds),3),np.int64)
    for p in range(len(ds)):
        aa=bb=-1
        for h in range(8):
            s,i,j,t=choose(ds[p],L,h,6,x,None if q is None else q[p])
            if h==0:aa,bb=i,j
            if h<=2:
                assert aa==i and bb==j
                k[p,h]=t
            z[p,h]=s
    return z,k

def evaluate(x,q,cuts):
    # x is grouped by class. All rows are unit vectors, positions break ties.
    ns=np.diff(cuts);best=np.full((len(q),8),np.inf)
    pred=np.zeros((len(q),8),int);parts=[]
    dif=np.zeros((len(q),3),np.int64)
    for c,(a,z) in enumerate(zip(cuts,cuts[1:])):
        v=x[a:z];L=np.maximum(0,2-2*(v@v.T));np.fill_diagonal(L,0);parts.append(L.ravel())
        scores,k=score_class(np.ascontiguousarray(2-2*(q@v.T)),L,v,q)
        assert np.max(scores[:,6,None]-scores[:,[0,1,2,3]]) < 1.e-9
        dif+=k[:,[2,2,0]]!=k[:,[0,1,1]]
        pred[scores<best]=c;best=np.minimum(best,scores)
    assert np.isfinite(best).all()
    return pred,dif,np.r_[0,np.cumsum(ns**2)],np.concatenate(parts)
