"""Single-core, per-request benchmark and verification for fixed-pair completion.
Inputs are separate, locally held ordered float64 arrays. Archive root must include
cross/public and revision/public. No encoder or label is called by a route.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, platform, sys, time
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS',
            'OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np
# Numerical routes and regression tests need only NumPy. Timing still
# requires the complete pinned benchmark environment.
try:
    import psutil, numba
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError:
    psutil=None

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'revision/public/kernels.py').exists())
sys.path.insert(0,str(ROOT/'revision/public'))
from kernels import njit, prep, route, segment, face, guarded, coordinate_scores, GUARD

# Empirical numerical guards for unit-scale inputs. No formal roundoff bound.
MARGIN=1e-10
CLOCK=time.perf_counter_ns
@njit
def pair(d,L):
    a=d.argmin()
    best=np.inf
    b=-1
    t=0.
    for j in range(len(d)):
        if j!=a:
            score,step=segment(d[a],d[j],L[a,j])
            if score<best:
                b,best,t=j,score,step
    return a,b,best,t

@njit
def completion(d,L,x,q,a,b,R,t,v):
    """Only for nearest a and a J-minimizing b in the same pool."""
    A=L[a,b]
    B=L[a,v]
    C=L[b,v]
    cross=.5*(A+B-C)
    det=A*B-cross*cross
    D=(1.-t)*B+t*C-t*(1.-t)*A
    h=.5*(R+D-d[v])
    if D<=GUARD or guarded(A,B,C):
        return coordinate_scores(x,q,a,b,v)[2],3
    if abs(h)<=GUARD or t<=GUARD or t>.5+GUARD:
        return min(R,face(d,L,a,b,v)),4
    if h<0.:
        return R,0
    m=det/A
    alpha=cross/A-t
    K=(1.-t)*m-h*(1.-t-alpha)
    if abs(K)<=GUARD or m<=GUARD:
        return min(R,face(d,L,a,b,v)),4
    if K>0.:
        return R-h*h/m,1
    return min(R,segment(d[b],d[v],C)[0]),2

@njit
def direct(d,cuts,off,tables,x,q):
    # Strict comparison in input order preserves the first exact tie.
    best=np.inf
    winner=-1
    for c in range(len(cuts)-1):
        lo,hi=cuts[c],cuts[c+1]
        n=hi-lo
        L=tables[off[c]:off[c+1]].reshape(n,n)
        dx=d[lo:hi]
        X=x[lo:hi]
        a,b,R,t=pair(dx,L)
        cost=dx[0] if n==1 else R if n==2 else np.inf
        for v in range(n):
            if v!=a and v!=b:
                score,_=completion(dx,L,X,q,a,b,R,t,v)
                if score<cost:cost=score
        if cost<best:winner,best=c,cost
    return winner

def serve(method,x,q,cuts,off,L):
    d=2.-2.*(x@q)
    if method==0:
        return route(d,cuts,off,L,0,x,q)[0],0,0.
    if method==1:
        y,gap=route(d,cuts,off,L,2,x,q)
        if gap>MARGIN:
            return y,0,gap
        start=CLOCK()
        answer=direct(d,cuts,off,L,x,q)
        return answer,CLOCK()-start,gap
    return direct(d,cuts,off,L,x,q),0,0.

def measure(data,off,L):
    x,q,cuts,gold=data
    assert min(np.diff(cuts))>=3
    times=np.zeros((len(q),3,4),dtype='i8')
    pred=np.full((len(q),3),-1,dtype='i4')
    gap=np.empty(len(q))
    for query in q[:3]:
        for method in range(3):
            serve(method,x,query,cuts,off,L)
    for r in range(3):
        for pos in range(len(q)):
            i=len(q)-1-pos if r==1 else pos
            query=q[i]
            for j in range(3):
                method=(pos+r+j)%3
                t=CLOCK()
                label,extra,g=serve(method,x,query,cuts,off,L)
                times[i,r,method]=CLOCK()-t
                if r:assert pred[i,method]==label
                pred[i,method]=label
                if method==1:
                    if r:assert gap[i]==g
                    times[i,r,3]=extra
                    gap[i]=g
    assert np.all(pred[:,1]==pred[:,2])
    assert np.all((times[:,:,3]>0)==(gap[:,None]<=MARGIN))
    return times,pred,gap

def load(inputs,key,hashes):
    with np.load(inputs/(key+'.npz'),allow_pickle=False) as z:
        arrays=[]
        for k in ('x','q','cuts','gold'):
            a=np.ascontiguousarray(z[k])
            assert hashlib.sha256(a.tobytes()).hexdigest()==hashes[k]
            arrays.append(a)
        return tuple(arrays)

def panels():
    with (ROOT/'revision/public/inputs.csv').open(newline='',encoding='ascii') as f:
        for h in csv.DictReader(f):
            yield h['task']+'-'+h['budget'],h

def run(inputs,out,cpu):
    if psutil is None:
        raise RuntimeError("Install numba, psutil and threadpoolctl for timings")
    psutil.Process().cpu_affinity([cpu])
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        for key,h in panels():
            path=out/(key+'.npz')
            if path.exists():raise FileExistsError(path)
            data=load(inputs,key,h)
            off,L=prep(data[0],data[2])
            times,pred,gap=measure(data,off,L)
            assert psutil.Process().cpu_affinity()==[cpu]
            assert all(t['num_threads']==1 for t in threadpool_info())
            np.savez_compressed(path,times=times,pred=pred,gap=gap)
            print(key,len(pred),int((gap<=MARGIN).sum()),int((pred[:,0]!=pred[:,2]).sum()),flush=True)
        info=dict(cpu=cpu,python=platform.python_version(),numpy=np.__version__,
                  numba=numba.__version__,system=platform.system(),processor=platform.processor(),
                  pools=[{k:t.get(k) for k in ('user_api','internal_api','num_threads','version','architecture')}
                         for t in threadpool_info()])
        (out/'environment.json').write_text(json.dumps(info,indent=2)+'\n',encoding='ascii')
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs',type=Path)
    cli.add_argument('private_output',type=Path)
    cli.add_argument('--cpu',type=int,default=6)
    a=cli.parse_args()
    run(a.inputs,a.private_output,a.cpu)
