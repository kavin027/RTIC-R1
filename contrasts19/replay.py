"""Replay choice, refitting and four-example contrasts from anonymous counts.

The standard library suffices for the public tables. Use --supplement DIR with
NumPy to reconstruct and compare counts using the archived row-level evidence.
"""
import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METHODS = "NE NS NT RE RS RT FW3 Seq4 Seq8 Exact B4 Line4 H4".split()
FIELDS = ["budget", "stratum", *METHODS]
DRAW = ["draw", "stratum", *METHODS[:6]]
BUDGETS = ("full", "cap10")


def rows(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8-sig", newline="") as fh:
        yield from csv.DictReader(fh)


def raw_counts(root):
    import numpy as np
    cases = [r for r in rows(root / "revision/public/cases.csv.gz") if r["task"] == "MICCS"]
    seq = list(rows(root / "round2/sensitivity/paths.csv.gz"))
    exact = [r for r in rows(root / "revision/search/public/patterns.csv") if r["catalog"] == "MICCS"]
    counts, draws = Counter(), Counter()
    for budget in BUDGETS:
        def ordered(records, key="row"):
            subset = [r for r in records if r["budget"] == budget]
            assert len({int(r[key]) for r in subset}) == len(subset) == 8800
            return sorted(subset, key=lambda r: int(r[key]))
        base, path, exhaustive = ordered(cases), ordered(seq), ordered(exact, "query")
        key = f"MICCS-{budget}.npz"
        with np.load(root / "four/rows" / key, allow_pickle=False) as f:
            pred = f["pred"]
        with np.load(root / "binding17/rows" / key, allow_pickle=False) as f:
            gold = f["gold"]
        assert pred.shape == (8800, 4) and gold.shape == (8800,)
        # Anonymous method codes denote correctness by zero. Code values for
        # wrong classes are local to a file. Do not compare them between files.
        for i, (a, s, p) in enumerate(zip(base, path, exhaustive)):
            assert i == int(a["row"]) == int(s["row"]) and a["stratum"] == s["stratum"]
            t, b, l, h = (int(z) for z in pred[i] == gold[i])
            assert t == (a["RT"] == "0") == (p["R1"] == "0")
            assert (a["C"] == "0") == (p["C"] == "0")
            assert (a["RS"] == "0") == (s["seq3"] == "0")
            assert (a["Seq8"] == "0") == (s["seq8"] == "0")
            ok = [int(a[m] == "0") for m in METHODS[:7]]
            rest = [int(s[k] == "0") for k in ("seq4", "seq8")]
            counts[(budget, int(a["stratum"]), *ok, *rest, int(p["Exact"] == "0"), b, l, h)] += 1
    for r in rows(root / "revision/public/draws.csv.gz"):
        if r["task"] == "MICCS":
            # Draw data are correctness flags (one for a correct answer).
            draws[tuple(int(r[k]) for k in DRAW)] += 1
    return counts, draws


def serialize(path, fields, records):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields + ["n"])
        for key, n in sorted(records.items()):
            w.writerow([*key, n])


def load(path, fields):
    records = Counter()
    for r in rows(path):
        k = tuple(r[f] if f == "budget" else int(r[f]) for f in fields)
        assert k not in records and int(r["n"]) > 0 and set(k[2:]) <= {0, 1}
        records[k] = int(r["n"])
    return records


def calculate(counts, draws):
    def report(d, total=8800):
        def aggregate(fn):
            return sum(n * fn(r) for r, n in d)
        def paired(a, b):
            return tuple(aggregate(lambda r: r[b]-r[a] == k) for k in (1, -1))
        def inter(r):
            return r["RT"] - r["RE"] - r["NT"] + r["NE"]
        assert aggregate(lambda r: 1) == total
        impact = {j: sum(n * inter(r) for r, n in d if r["stratum"] == j)
                  for j in range(17)}
        mr = mean(impact[j] / aggregate(lambda r: r["stratum"] == j) for j in impact)
        return aggregate, paired, impact, 100 * mr

    for budget in BUDGETS:
        data = [(dict(zip(FIELDS, k)), n) for k, n in counts.items() if k[0] == budget]
        total, pair, impact, _ = report(data)
        is_full = budget == "full"
        expect = [(221,145),(16,12),(28,17),(151,90)] if is_full else [(148,88),(25,13),(33,29),(222,104)]
        for (a,b), check in zip([("FW3","RT"),("RS","RT"),("Seq4","H4"),("Exact","H4")],expect):
            assert pair(a,b) == check
            print(budget,a,"->",b,"fix, loss",check)
        assert total(lambda r: r["Seq4"]) == (6989 if is_full else 4691)
        print("Seq4 MR", round(100*mean(total(lambda r:r["Seq4"]*(r["stratum"]==j)) /
                total(lambda r:r["stratum"]==j) for j in range(17)),2))
        common = tuple(total(lambda r: r["H4"] == r["Line4"] == 1-x and r["B4"] == x) for x in [0,1])
        assert common == ((165,73) if is_full else (227,94))
        print("H4 and Line4 shared fixes and losses vs B4",common)
        if not is_full:
            assert sum(impact.values()) == 124 and sum(k>0 for k in impact.values()) == 14
            assert max(impact.values()) == 85 and total(lambda r: r["stratum"] != 1) == 6133
            assert impact[1] == 85
            print("Interaction counts by anonymous intent",impact)
    mr_all=[]
    for j in range(6):
        data = [(dict(zip(DRAW,k)),n) for k,n in draws.items() if k[0]==j]
        total, _, impact, mr = report(data)
        mr_all.append(mr)
        net=total(lambda r:r["RT"]-r["RS"])
        assert (sum(impact.values()),net) == ([124,89,125,145,110,15][j],[12,8,-2,-3,2,6][j])
        print("draw, signed interaction, RT-RS, macro interaction",j,sum(impact.values()),net,round(mr,3))
    assert [round(f,2) for f in (min(mr_all),max(mr_all))] == [-0.52,3.86]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement",type=Path)
    parser.add_argument("--export",type=Path,help="Write fresh counts in a new directory")
    args=parser.parse_args()
    data=HERE
    if args.supplement:
        c0,d0=raw_counts(args.supplement)
    if args.export:
        if not args.supplement: parser.error("--export needs --supplement")
        args.export.mkdir(parents=True,exist_ok=False)
        data=args.export
        serialize(data/"common.csv",FIELDS,c0)
        serialize(data/"draws.csv",DRAW,d0)
    c,d=load(data/"common.csv",FIELDS),load(data/"draws.csv",DRAW)
    if args.supplement: assert (c,d)==(c0,d0)
    calculate(c,d)
    print("PASS paired support contrasts, intent contributions and registration draws")
