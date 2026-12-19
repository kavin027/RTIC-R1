"""Recompute fourth-choice and sensitivity contrasts using public grouped counts."""
import argparse
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = 'T3 LB LL LH BB BL BH XB XL XH'.split()
PANELS = [('Six','full'),('Six','cap10'),('MICCS','full'),('MICCS','cap10')]


def count_rows(folder, dest):
    pool = []
    for file in sorted((folder/'checks20/rows').glob('*.npz')):
        task, budget = file.stem.split('-')
        with np.load(file) as p, np.load(folder/'binding17/rows'/file.name) as g, \
                np.load(folder/'four/rows'/file.name) as prev:
            pred = p['pred']
            np.testing.assert_array_equal(pred[:,:4], prev['pred'])
            np.testing.assert_array_equal(pred[:,4], pred[:,7])
            gold = g['gold']
            patterns, n = np.unique(np.column_stack([gold,pred==gold[:,None]]).astype(int),
                                    axis=0,return_counts=True)
            pool.extend([[task,budget,*row,num] for row,num in zip(patterns,n)])
    with dest.open('w', newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['task','budget','stratum',*NAMES,'n'])
        w.writerows(pool)


def grouped(path, pick, keys):
    with path.open(encoding='utf-8-sig') as f:
        data = [r for r in csv.DictReader(f) if pick(r)]
    ids = [(r.get('task',''),int(r['stratum'])) for r in data]
    strata = np.array([sorted(set(ids)).index(i) for i in ids])
    return np.array([int(r['n']) for r in data]), strata, {
        k:np.array([int(r[k]) for r in data]) for k in keys}


def contrast(n, strata, terms, seed):
    # Each cluster of identical outcomes has empirical mass n. Paired multinomial
    # sampling is equivalent to drawing the requests within a fixed intent.
    M = np.stack(list(terms.values()),axis=1)
    rng = np.random.default_rng(seed)
    samples = np.zeros((10000,M.shape[1]), dtype=np.int64)
    for key in np.unique(strata):
        m = strata == key
        cnt = n[m].sum()
        samples += rng.multinomial(cnt,n[m]/cnt,10000) @ M[m]
    for j,name in enumerate(terms):
        ci=np.percentile(samples[:,j]*100/n.sum(),[2.5,97.5])
        v = M[:,j]
        net = int(n@v)
        yield [name,n.sum(),net,*(f'{w:.5f}' for w in [100*net/n.sum(),*ci])]


def report(output):
    results = []
    for i,(p,b) in enumerate(PANELS):
        n,g,T = grouped(HERE/'patterns.csv',
                lambda r:r['budget']==b and (r['task']=='MICCS') == (p=='MICCS'),NAMES)
        assert n.sum() == (8800 if p=='MICCS' else 5421)
        print(p,b,dict((k,int(n@v)) for k,v in T.items()))
        pairs={}
        for letter in 'LBX':
            for a,c in [(letter+'B','T3'),(letter+'H',letter+'B'),(letter+'H',letter+'L')]:
                pairs[a+'-'+c]=T[a]-T[c]
        for label in ['B','X']:
            pairs['diff'+label]=pairs['LH-LB']-pairs[label+'H-'+label+'B']
        for row in contrast(n,g,pairs,202620+i):
            key=row[0]
            if '-' in key:
                a,c=key.split('-')
                fixes,losses=n@(T[a]*(1-T[c])),n@(T[c]*(1-T[a]))
            else:
                fixes=losses=''
            results.append([p,b,*row,fixes,losses])
    for i in range(2):
        n,g,T=grouped(HERE.parent/'contrasts19/draws.csv',
            lambda r:r['draw']==('0','5')[i] and (i==1 or r['stratum']!='1'),
            'NE NT RE RT'.split())
        d=T['RT']-T['NT']
        for row in contrast(n,g,{'direct':d,'I':d-T['RE']+T['NE']},202640+i):
            results.append(['MICCS',('omit-largest','draw5')[i],*row,'',''])
    with output.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('task,budget,comparison,n,net,pp,lo,hi,fix,loss'.split(','))
        w.writerows(results)


def matched():
    for budget in ['full','cap10']:
        n,g,T=grouped(HERE.parent/'contrasts19/common.csv',lambda r:r['budget']==budget,
                      'NT RS RT'.split())
        a,b,c=T['NT'],T['RS'],T['RT']
        print(budget,'RT against NT, fixes and losses, shared with RS:',
              n@((1-a)*c), n@(a*(1-c)), n@((1-a)*b*c), n@(a*(1-c)*(1-b)))


if __name__=='__main__':
    import tempfile
    parser=argparse.ArgumentParser()
    parser.add_argument('--supplement', type=Path)
    parser.add_argument('--create',action='store_true',help='Use in a fresh analysis directory only')
    args=parser.parse_args()
    if args.create:
        assert args.supplement and not (HERE/'patterns.csv').exists()
        count_rows(args.supplement,HERE/'patterns.csv')
        report(HERE/'paired.csv')
    else:
        with tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp)/'computed.csv'
            if args.supplement:
                count_rows(args.supplement,dst)
                assert dst.read_text()==(HERE/'patterns.csv').read_text()
            report(dst)
            assert dst.read_text()==(HERE/'paired.csv').read_text()
    matched()
    with (HERE.parent/'cross20/selection.csv').open() as handle:
        panels=[r for r in csv.DictReader(handle) if r['task'] in ('Dev6','MICCS')]
    assert len(panels)==4
    # A non-improving sequential optimum implies that no face (or edge) can
    # improve. Check the actual subset on individual cells in the supplement.
    assert all(r['S_flat']==r['T_flat'] for r in panels)
    assert sum(int(r['E_flat'])-int(r['S_flat']) for r in panels)==774600
    assert sum(int(r['eligible']) for r in panels)==957478
    print('Fourth-choice and registry analyses verified')
