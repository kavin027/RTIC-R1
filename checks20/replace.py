"""Reverse the fourth selection objective. Frozen arrays remain local."""
from pathlib import Path
import csv
import argparse
import hashlib
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "four"))
from regenerate import njit, segment, face, choose, weights, solid, load, prep


@njit
def scores(ds, L, x, qs):
    # T3 followed by (B4, Line4, H4) for three choices.
    out = np.empty((len(ds), 10))
    counters = np.zeros(5, dtype=np.int64)
    for row in range(len(ds)):
        d, q = ds[row], qs[row]
        T, i, j, k = choose(d, L, 4, 6, x, q)
        out[row, :] = T
        if len(x) == 3:
            continue
        u, v = weights(d, L, x, q, i, j, k)
        p = 1.0 - u - v
        z = p*u*L[i,j] + p*v*L[i,k] + u*v*L[j,k]
        keys = np.full(3, np.inf)
        idx = np.full(3, -1)
        tied = False
        for h in range(len(x)):
            if h == i or h == j or h == k:
                continue
            ell = p*L[i,h] + u*L[j,h] + v*L[k,h] - z
            linear = segment(T, d[h], ell)[0]
            boundary = min(T, face(d,L,i,j,h,x,q), face(d,L,i,k,h,x,q),
                           face(d,L,j,k,h,x,q))
            if boundary < keys[1]:
                tied = False
            elif boundary == keys[1]:
                tied = True
            for t in range(3):
                key = linear if t == 0 else boundary
                if key < keys[t] or (t == 2 and key == keys[t]):
                    keys[t] = key
                    idx[t] = h
                    out[row, 1+3*t] = boundary
                    out[row, 2+3*t] = linear
        for t in range(3):
            out[row,3+3*t] = solid(d,L,x,q,i,j,k,idx[t],out[row,1+3*t])
            assert out[row,3+3*t] <= out[row,2+3*t] + 1.e-10
        assert out[row,4] <= out[row,1] and out[row,4] == out[row,7]
        assert out[row,2] <= min(out[row,5],out[row,8])
        counters[0] += 1
        counters[1] += tied
        counters[2] += keys[1] == T
        counters[3] += idx[1] != idx[0]
        counters[4] += idx[2] != idx[1]
    return out, counters


def generate(inputs, dest, original):
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with (HERE.parent/'revision/public/inputs.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for h in rows:
        name = h['task']+'-'+h['budget']+'.npz'
        x, q, cuts = load(inputs, h)
        off, L = prep(x,cuts)
        s = np.empty((len(q),len(cuts)-1,10))
        counts = np.zeros(5,dtype=int)
        for c,(a,b) in enumerate(zip(cuts,cuts[1:])):
            ds = np.ascontiguousarray(2.0-2.0*(q@x[a:b].T))
            s[:,c], z = scores(ds, L[off[c]:off[c+1]].reshape(b-a,b-a), x[a:b], q)
            counts += z
        assert counts[1] == counts[4]
        assert np.isfinite(s).all()
        pred = s.argmin(axis=1).astype('uint8')
        if original:
            with np.load(original/name) as old:
                np.testing.assert_array_equal(pred[:,:4],old['pred'])
        with np.load(inputs/name,allow_pickle=False) as data:
            y = data['gold']
            assert hashlib.sha256(y.tobytes()).hexdigest() == h['gold']
        np.savez_compressed(dest/name, pred=pred)
        out.append([h['task'], h['budget'], *counts])
        print(name, (pred == y[:,None]).sum(axis=0), counts, flush=True)
    with (dest.parent/'ties.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['task','budget','eligible','ties','no_gain','different','tie_flips'])
        writer.writerows(out)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument('inputs',type=Path)
    p.add_argument('out_rows',type=Path)
    p.add_argument('--original',type=Path)
    a=p.parse_args()
    generate(a.inputs,a.out_rows,a.original)
