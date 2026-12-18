"""Replay paired summary tables from de-identified outcome counts or local audit NPZs."""
import argparse
import csv
import io
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CATALOGS = ("BANKING77", "Curekart", "HWU64", "QIC", "SNIPS", "SOFMattress")
BUDGETS = ("full", "cap10")
METHODS = ("Point", "Segment", "Boundary", "R1", "Near3", "Seq3", "NearBoundary")
PAIRS = ((6, 4), (2, 3), (6, 2), (4, 3))
SEED, REPS = 20261216, 10000
M = len(METHODS)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def outcome(pred, gold):
    # 0 means correct. Repeated wrong labels share a nonzero code within one row.
    codes = {gold: 0}
    return ''.join(str(codes.setdefault(k, len(codes))) for k in pred)


def load_local(directory):
    patterns = []
    for task in CATALOGS:
        refs, methods = [], []
        for budget in BUDGETS:
            with np.load(directory / f"{task}-{budget}.npz", allow_pickle=False) as a:
                y, p = a["gold"], a["pred"]
                np.testing.assert_array_equal(a["row"], np.arange(len(y)))
                np.testing.assert_array_equal(a["methods"], METHODS)
                np.testing.assert_array_equal(a["score"].argmin(axis=1), p)
                refs.append(y)
                methods.append(p)
        np.testing.assert_array_equal(*refs)
        for h, label in enumerate(np.unique(refs[0])):
            frequencies = Counter(tuple(outcome(p[i], label) for p in methods)
                                  for i in np.flatnonzero(refs[0] == label))
            for key in sorted(frequencies):
                patterns.append([task, h, *key, frequencies[key]])
    return patterns


def resample(strata, rng):
    # Reuse the exact draws from the original six readouts. Conditional splits
    # refine a coarse multinomial draw into the joint draw for all seven.
    coarse, result = {}, {}
    for k in sorted(strata):
        groups = defaultdict(list)
        for a, b in sorted(strata[k]):
            groups[a[:-1], b[:-1]].append((a, b))
        keys = sorted(groups)
        freq = np.array([sum(strata[k][v] for v in groups[q]) for q in keys])
        draws = rng.multinomial(freq.sum(), freq/freq.sum(), size=REPS)
        coarse[k] = [(groups[q], draws[:, j]) for j, q in enumerate(keys)]
    for k in sorted(strata):
        parts = {}
        for variants, remaining in coarse[k]:
            n = sum(strata[k][v] for v in variants)
            for v in variants[:-1]:
                parts[v] = rng.binomial(remaining, strata[k][v]/n)
                n -= strata[k][v]
                remaining = remaining - parts[v]
            parts[variants[-1]] = remaining
        result[k] = np.column_stack([parts[v] for v in sorted(strata[k])])
    return result


def calc(patterns):
    # One 14-column paired resample per stratum, shared by all readouts and budgets.
    strata = defaultdict(dict)
    for task, h, full, cap, n in patterns:
        k = task, int(h)
        require(task in CATALOGS and (full, cap) not in strata[k] and int(n) > 0, 'bad count')
        for s in (full, cap):
            require(len(s) == M and outcome(list(map(int, s)), 0) == s, 'bad pattern')
        strata[k][(full, cap)] = int(n)
    rng = np.random.default_rng(SEED)
    sampled = resample(strata, rng)
    snapshots = []
    for task in CATALOGS:
        keys = sorted(k for k in strata if k[0] == task)
        require(len(keys) > 0, f"missing {task}")
        # Row zero stores the observed values. Rows 1..10000 are bootstrap draws.
        hits = np.zeros((REPS+1, 2*M), dtype=np.int64)
        macro = np.zeros_like(hits, dtype=float)
        count_list, partitions = [], []
        for k in keys:
            joint = sorted(strata[k])
            c = np.asarray([strata[k][v] for v in joint], dtype=np.int64)
            codes = np.asarray([list(map(int, a+b)) for a, b in joint])
            draw = sampled[k]
            counts = np.vstack((c, draw)) @ (codes == 0).astype(np.int64)
            hits += counts
            macro += counts / c.sum()
            partitions.append(codes)
            count_list.append(c)
        snapshots.append((task, hits, macro / len(keys), np.vstack(partitions),
                          np.concatenate(count_list)))
    snapshots.append(("six", sum(s[1] for s in snapshots),
                      np.mean([s[2] for s in snapshots], axis=0),
                      np.vstack([s[3] for s in snapshots]),
                      np.concatenate([s[4] for s in snapshots])))
    summary, contrasts, interactions = [], [], []
    fmt = lambda x: f"{x:.8f}"
    for b, budget in enumerate(BUDGETS):
        for task, hits, macro, partition, c in snapshots:
            n = c.sum()
            for m in (6, 4, 2, 3):
                name = METHODS[m]
                i = b*M + m
                summary.append([task, budget, name, n, hits[0, i], fmt(100*hits[0, i]/n),
                                fmt(100*macro[0, i])])
            for p, q in PAIRS:
                i, j = b*M+p, b*M+q
                before, after = partition[:, i], partition[:, j]
                switched = c[before != after].sum()
                fixes = c[(before != 0) & (after == 0)].sum()
                losses = c[(before == 0) & (after != 0)].sum()
                require(fixes-losses == hits[0, j]-hits[0, i], 'inconsistent paired counts')
                row = [task, budget, METHODS[p], METHODS[q], n, switched, fixes, losses,
                       fixes-losses]
                for d in (100*(hits[:, j]-hits[:, i])/n, 100*(macro[:, j]-macro[:, i])):
                    lo, hi = np.quantile(d[1:], [0.025, 0.975], method="linear")
                    row.extend(map(fmt, [d[0], lo, hi]))
                contrasts.append(row)
            a, b1, c1, d = (b*M + t for t in (6, 4, 2, 3))
            def interaction(arr):
                return (arr[:, d]-arr[:, c1])-(arr[:, b1]-arr[:, a])
            delta = interaction(hits)
            row = [task, budget, n, delta[0]]
            for effect in (100*delta/n, 100*interaction(macro)):
                lo, hi = np.quantile(effect[1:], [0.025, 0.975], method="linear")
                row.extend(map(fmt, [effect[0], lo, hi]))
            interactions.append(row)
    return summary, contrasts, interactions


def table(header, rows):
    s = io.StringIO()
    w = csv.writer(s, lineterminator='\n')
    w.writerow(header.split())
    w.writerows(rows)
    return s.getvalue()


def replay(audits=None):
    files = {}
    if audits is not None:
        patterns = load_local(audits)
        files['counts.csv'] = table("catalog stratum full cap10 count", patterns)
    else:
        with (HERE/'counts.csv').open(encoding='utf8', newline='') as f:
            reader = csv.reader(f)
            require(next(reader) == 'catalog stratum full cap10 count'.split(), 'counts header')
            patterns = list(reader)
    summary, contrasts, interactions = calc(patterns)
    files['interaction.csv'] = table(
        'catalog budget n net acc_pp acc_low acc_high macro_pp macro_low macro_high', interactions)
    files['summary.csv'] = table('catalog budget method n correct acc_pct macro_pct', summary)
    files['pairs.csv'] = table(
        'catalog budget before after n switched fixes losses net acc_pp acc_low acc_high '
        'macro_pp macro_low macro_high', contrasts)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audits", type=Path, help="Use a local directory of 12 score.py NPZs")
    parser.add_argument("--output", type=Path, help="Write new CSVs instead of checking packaged ones")
    args = parser.parse_args()
    files = replay(args.audits)
    for name, content in files.items():
        if args.output:
            with (args.output/name).open('x', encoding='utf8', newline='') as f:
                f.write(content)
        else:
            require((HERE/name).read_text(encoding='utf8') == content, f"mismatch in {name}")
    print("Wrote" if args.output else "PASS. Verified", ', '.join(files))


if __name__ == "__main__":
    main()
