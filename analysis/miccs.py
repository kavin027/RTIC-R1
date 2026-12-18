"""Reconstruct the four MICCS cells and paired contrasts from outcome counts."""
from pathlib import Path
from collections import defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP

def fmt(x):
    return str(Decimal(str(float(x))).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))

def display(arr):
    return "[" + ", ".join(map(fmt,arr)) + "]"
import numpy as np

def replay():
    groups = defaultdict(list)
    with Path(__file__).with_name('miccs_counts.csv').open(encoding='utf8') as f:
        for x in csv.DictReader(f):
            groups[int(x['stratum'])].append((list(map(int,x['full']+x['cap10'])), int(x['count'])))
    assert len(groups) == 17
    rng = np.random.default_rng(20261216)
    hits = np.zeros((2,4),int)
    macro = np.zeros_like(hits, float)
    draws = np.zeros((10000,2,4),int)
    draw_macro = np.zeros_like(draws, float)
    N = 0
    outcomes = []
    for k in sorted(groups):
        events,count = zip(*sorted(groups[k]))
        bits = np.asarray(events)
        counts = np.asarray(count)
        n = int(counts.sum())
        N += n
        sample = rng.multinomial(n,counts/n,size=10000)
        block = (counts@bits).reshape(2,4)
        boot = (sample@bits).reshape(10000,2,4)
        hits += block
        macro += block/n
        draws += boot
        draw_macro += boot/n
        outcomes.append((bits.reshape(-1,2,4),counts))
    assert N == 8800
    np.testing.assert_array_equal(hits, [[6525,6557,6700,6884],[4211,4373,4266,4552]])
    contrasts = {'NT-NE':[-1,1,0,0], 'RT-RE':[0,0,-1,1],
                 'RE-NE':[-1,0,1,0], 'RT-NT':[0,-1,0,1], 'I':[1,-1,-1,1]}
    for j,budget in enumerate(['Full','Cap-10']):
        print(budget, 'NE NT RE RT')
        print('Correct', hits[j], 'Acc (%)', (100*hits[j]/N).round(2),
              'MR (%)', (100*macro[j]/len(groups)).round(2))
        for name, w in contrasts.items():
            delta = hits[j] @ w
            ci = np.percentile(100*(draws[:,j]@w)/N,[2.5,97.5])
            mr_ci = np.percentile(100*(draw_macro[:,j]@w)/len(groups),[2.5,97.5])
            changes = []
            if name != 'I':
                changes = [sum(counts[bits[:,j]@w==k].sum() for bits,counts in outcomes)
                           for k in (1,-1)]
            print(name, 'net', int(delta), 'Acc pp', fmt(100*delta/N), display(ci),
                  'MR pp', fmt(100*(macro[j]@w)/len(groups)), display(mr_ci),
                  'fix/loss', list(map(int,changes)) if changes else 'n/a')
            if j == 1 and name == 'I':
                assert delta == 124
                np.testing.assert_allclose(ci,100*np.array([70,177])/8800)
                var = 0.
                for bits,counts in outcomes:
                    d = bits[:,j]@w
                    var += counts@(d*d) - (counts@d)**2/counts.sum()
                print('SE analytic %.3f, simulated %.3f' % (
                    100*np.sqrt(var)/N, 100*np.std(draws[:,j]@w)/N))
    print("PASS. Checked MICCS counts and primary interval.")

if __name__ == '__main__':
    replay()
