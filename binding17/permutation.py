"""No references enter the grouped randomization. Stable local integer IDs."""
from pathlib import Path
import hashlib
import numpy as np

NREP=100
def lock():
    p=Path(__file__).resolve().parent
    digest=hashlib.sha256((p/'design.md').read_bytes()).hexdigest()
    assert digest==(p/'lock.sha256').read_text().strip().lower()=='de61e9d56ce79674636b64d4091381aa65022b14e2c261eb59a9a482b6b00dbf'

def generators(panel,kind):
    return [np.random.Generator(np.random.PCG64(np.random.SeedSequence([1729,panel,kind,r]))) for r in range(NREP)]

def support_key(v):
    a,b,c=np.sort(v.astype('i8'),axis=1).T
    return (a*65536+b)*65536+c

def cycle(group,streams):
    """Sort inside each group on independent random keys, then follow a cycle."""
    idx=np.argsort(group,kind='stable')
    keys=np.stack([s.random(len(group)) for s in streams])
    g=group[idx]
    starts=np.r_[0,np.flatnonzero(g[:-1]!=g[1:])+1]
    ends=np.r_[starts[1:],len(g)]
    # Generate keys in group order, then order by (group id, random key).
    order=idx[np.lexsort((keys,np.broadcast_to(g,keys.shape)),axis=-1)]
    nxt=np.arange(1,len(g)+1)
    nxt[ends-1]=starts
    donor=np.empty(order.shape,dtype='<i4')
    np.put_along_axis(donor,order,order[:,nxt],axis=1)
    eligible=int((ends-starts>1)@(ends-starts))
    # Both order and nxt are permutations. Every original triple occurs once.
    assert (group[donor]==group).all()
    assert np.all((donor!=np.arange(len(g))).sum(axis=1)==eligible)
    return donor,eligible
