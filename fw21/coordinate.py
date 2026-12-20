"""Independent readout for actual supports. Selection is checked separately."""
import numpy as np
from numba import njit

@njit(cache=False, inline="always")
def step(inner, norm2):
    if norm2 <= 0. or inner <= 0.:
        return 0.
    return 1. if inner >= norm2 else inner/norm2

@njit(cache=False)
def coordinate(x, q, cuts, vertices):
    # E and S use explicit coordinate vectors. T uses reorthogonalized
    # Gram-Schmidt, with the longer vector first, plus the closed boundary.
    n, classes, selectors, _ = vertices.shape
    out = np.zeros((n, classes, selectors*3), dtype=np.float64)
    dim = x.shape[1]
    z = np.empty(dim, dtype=np.float64)
    u = np.empty(dim, dtype=np.float64)
    v = np.empty(dim, dtype=np.float64)
    for c in range(classes):
        base = cuts[c]
        for r in range(n):
            for selector in range(selectors):
                a, b, d = vertices[r,c,selector]
                # Missing vertices collapse to an existing endpoint. In the
                # two-point case there is no second projection toward a new point.
                if b < 0:
                    b, d = (d if d >= 0 else a), -1
                has_third = d >= 0
                if d < 0:
                    d = a
                a += base
                b += base
                d += base
                uz = uu = vv = vz = uv = ww = wz = 0.
                for j in range(dim):
                    z[j] = q[r,j] - x[a,j]
                    u[j] = x[b,j] - x[a,j]
                    v[j] = x[d,j] - x[a,j]
                    w = v[j]-u[j]
                    uz += u[j]*z[j]
                    uu += u[j]*u[j]
                    vv += v[j]*v[j]
                    vz += v[j]*z[j]
                    uv += u[j]*v[j]
                    ww += w*w
                    wz += w*(z[j]-u[j])
                ab, ad, bd = step(uz,uu), step(vz,vv), step(wz,ww)
                dab = dad = dbd = h = den = 0.
                for j in range(dim):
                    first = z[j]-ab*u[j]
                    dab += first*first
                    dad += (z[j]-ad*v[j])**2
                    dbd += ((z[j]-u[j])-bd*(v[j]-u[j]))**2
                    w = v[j]-ab*u[j]
                    h += w*first
                    den += w*w
                edge = min(dab,dad,dbd) if has_third else dab
                seq = dab
                if has_third:
                    t = step(h, den)
                    seq = 0.
                    for j in range(dim):
                        seq += ((z[j]-ab*u[j])-t*(v[j]-ab*u[j]))**2
                tri = edge
                if uu > 0. and vv > 0. and ww > 0.:
                    long, short = (u, v) if uu >= vv else (v, u)
                    ll = max(uu,vv)
                    fraction = uv/ll
                    corr = 0.
                    for j in range(dim):
                        corr += long[j]*(short[j]-fraction*long[j])
                    fraction += corr/ll
                    norm2 = inner = 0.
                    for j in range(dim):
                        orth = short[j]-fraction*long[j]
                        norm2 += orth*orth
                        inner += orth*z[j]
                    if norm2 > 0.:
                        small = inner/norm2
                        large = (uz if uu >= vv else vz)/ll - fraction*small
                        if small>=0. and large>=0. and small+large<=1.:
                            inside = 0.
                            for j in range(dim):
                                inside += ((z[j]-large*long[j])-small*short[j])**2
                            tri = min(edge,inside)
                out[r,c,3*selector] = edge
                out[r,c,3*selector+1] = seq
                out[r,c,3*selector+2] = tri
    return out

def protection(pred,gold):
    correct = pred==gold[:,None]
    out = {}
    all3 = correct[:,[0,3,6]].all(axis=1)
    for name,col in (("N",0),("F",3)):
        for label,mask in (("pair",correct[:,col]&correct[:,6]), ("all",all3)):
            prefix = name+"R_"+label+"_"
            x, y = ~correct[:,col+2], ~correct[:,8]
            out[prefix+"n"] = int(mask.sum())
            out[prefix+"x_only_loss"] = int((mask & x & ~y).sum())
            out[prefix+"r_only_loss"] = int((mask & y & ~x).sum())
            out[prefix+"both_loss"] = int((mask & x & y).sum())
            out[prefix+"neither_loss"] = int((mask & ~x & ~y).sum())
            out[prefix+"protection"] = out[prefix+"x_only_loss"] - out[prefix+"r_only_loss"]
    return out
