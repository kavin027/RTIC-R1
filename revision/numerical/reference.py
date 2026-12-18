"""Direct double precision projection, independent of the archived Gram scorer."""
import numpy as np
from numba import njit

EPS=np.finfo(np.float64).eps
BOUNDARY=1.e-10

@njit
def _step(h,l):
    return min(1.,max(0.,h/l)) if l>0 else 0.

@njit
def _dist(a,q):
    s=0.
    for i in range(len(q)):
        w=q[i]-a[i]
        s+=w*w
    return s

@njit
def _seg(a,b,q):
    h=l=0.
    for i in range(len(q)):
        v=b[i]-a[i]
        l+=v*v
        h+=(q[i]-a[i])*v
    t=_step(h,l)
    return t,t*(2*h-t*l)

@njit
def _projection(a,b,v,q,y,r,u,U,t,R,da,db,ga,gb):
    # QR of the two displacement columns by orthogonalization.
    # The second direction uses v-y, a shear of the original columns.
    # da,db denote point scores and ga,gb gains on av and bv.
    E=min(R,da-ga,db-gb)
    L=h=c=0.
    for p in range(len(q)):
        d=v[p]-y[p]
        h+=r[p]*d
        L+=d*d
        c+=u[p]*d
    s=_step(h,L)
    S=R-s*(2*h-s*L)
    T=min(E,S)
    if U==0. or L==0.:
        return E,S,T,0.,0,1
    alpha=c/U
    V=H=0.
    for p in range(len(q)):
        n=v[p]-y[p]-alpha*u[p]
        V+=n*n
        H+=n*r[p]
    # In the unsheared basis [b-a,v-a], det G=U*V and
    # sigma_max^2 <= trace G. Use a scale-free altitude test.
    trace=U+V+(alpha+t)**2*U
    rel=np.sqrt(U*V)/trace
    if rel<=len(q)*EPS:
        return E,S,T,0.,0,1
    kappa=min(1.,V/L)
    beta=H/V
    w=t-alpha*beta-t*beta
    # For the first segment the unconstrained coordinate equals t
    # unless t is clipped. Correct the latter case directly.
    if t==0. or t==1.:
        w+=np.dot(r,u)/U
    mn=min(w,beta,1.-w-beta)
    check=int(abs(mn)<=BOUNDARY or rel<1.e-7)
    if check:
        A=np.empty((len(q),2))
        A[:,0]=u
        A[:,1]=v-a
        z=np.linalg.lstsq(A,q-a,rcond=len(q)*EPS)[0]
        w,beta=z[0],z[1]
        mn=min(w,beta,1.-w-beta)
    if mn>=0.:
        # Evaluate the feasible residual directly.
        D=0.
        for p in range(len(q)):
            diff=(q[p]-a[p])-w*u[p]-beta*(v[p]-a[p])
            D+=diff*diff
        T=min(T,D)
    return E,S,T,kappa,check,0

@njit
def _triple(x,q,i,j,k):
    a=x[i];b=x[j];v=x[k]
    t,_=_seg(a,b,q)
    u=b-a
    y=a+t*u
    r=q-y
    R=_dist(y,q)
    U=_dist(a,b)
    ga=_seg(a,v,q)[1]
    gb=_seg(b,v,q)[1]
    E,S,T,kp,check,deg=_projection(a,b,v,q,y,r,u,U,t,R,_dist(a,q),_dist(b,q),ga,gb)
    return E,S,T,R,kp,check,deg

@njit
def reference(x,queries):
    """N-E/S/T, R-E/S/T, best completion T, R, optimum kappa, SVD and rank counts.
    Ordinal ties resolve to the first index, even for repeated vectors.
    """
    n=len(x)
    out=np.zeros((len(queries),11))
    ids=np.full((len(queries),7),-1,np.int32)
    for row in range(len(queries)):
        q=queries[row]
        dist=np.empty(n)
        for p in range(n):dist[p]=_dist(x[p],q)
        nr=np.argsort(dist,kind='mergesort')
        i=nr[0]
        a=x[i]
        ids[row,0]=ids[row,3]=i
        if n==1:
            out[row,:8]=dist[i]
            continue
        gain=np.zeros(n)
        high=-np.inf;j=-1;t=0.
        for p in range(n):
            if p==i:continue
            step,g=_seg(a,x[p],q)
            gain[p]=g
            if g>high:high=g;j=p;t=step
        ids[row,1]=ids[row,4]=j
        b=x[j];u=b-a;y=a+t*u;r=q-y
        R=_dist(y,q)
        if n==2:
            out[row,:8]=R
            continue
        ids[row,1]=nr[1];ids[row,2]=nr[2]
        E,S,T,_,_,f,dg=_triple(x,q,i,nr[1],nr[2])
        out[row,0]=E;out[row,1]=S;out[row,2]=T
        low=np.inf;best=np.inf
        U=_dist(a,b)
        for p in range(n):
            if p==i or p==j:continue
            v=x[p]
            gb=_seg(b,v,q)[1]
            E,S,T,kp,flag,deg=_projection(a,b,v,q,y,r,u,U,t,R,dist[i],dist[j],gain[p],gb)
            out[row,9]+=flag
            out[row,10]+=deg
            if S<low:
                low=S
                ids[row,5]=p
                out[row,3]=E;out[row,4]=S;out[row,5]=T
            if T<best:
                best=T
                ids[row,6]=p
                out[row,6]=T;out[row,8]=kp
        out[row,7]=R
    return out,ids
