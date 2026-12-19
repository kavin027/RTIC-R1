"""Replay aggregate results or check the anonymous cell triples (NumPy only)."""

import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ATOL = 1e-10
EDGES = (0.0, 0.5, 0.75, 0.90, 0.95, 0.99, 1.0)
KEYS = ("kappa", "delta_hull", "delta_line")


def read(path):
    with path.open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("w", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def compare(actual, expected):
    require(len(actual) == len(expected), "different number of rows")
    for a, b in zip(actual, expected):
        require(a.keys() == b.keys(), "different columns")
        for key, x in a.items():
            y = b[key]
            if isinstance(x, (float, np.floating)):
                require(np.isclose(x, float(y), atol=1e-14, rtol=1e-12), (key, x, y))
            else:
                require(str(x) == str(y), (key, x, y))


def bands(task, budget, kappa, delta_hull, delta_line):
    """One zero-gain group and angle bins restricted to positive H4 gains."""
    k, g, l = kappa, delta_hull, delta_line
    require(k.ndim == 1 and k.shape == g.shape == l.shape, "bad triple shape")
    require(all(np.isfinite(v).all() for v in (k, g, l)), "non-finite triple")
    require(np.all((k >= 0) & (k <= 1)) and np.all(g >= -ATOL), "bad kappa or gain")
    group = np.where(g > ATOL, 1 + np.searchsorted(EDGES[1:-1], k, side="right"), 0)
    records = []
    for index in range(len(EDGES)):
        mask = group == index
        if not mask.any():
            continue
        x, y, z = k[mask], g[mask], l[mask]
        slack = z - x * y
        gap = y - z
        loose = slack > ATOL
        records.append(dict(
            task=task, budget=budget, band=index, n=len(x),
            tight=int((np.abs(slack) <= ATOL).sum()),
            lower_viol=int((slack < -ATOL).sum()), upper_viol=int((gap < -ATOL).sum()),
            max_lower_over=float(max(0, -slack.min())),
            max_upper_over=float(max(0, -gap.min())),
            sum_kappa=x.sum(), sum_hull=y.sum(), sum_line=z.sum(),
            sum_lower=(x * y).sum(), sum_retention=(z / y).sum() if index else 0.0,
            sum_slack_loose=slack[loose].sum(), sum_gap_loose=gap[loose].sum(),
            max_slack=slack.max(), max_gap=gap.max(),
        ))
    return records


def select(rows, task, budget):
    return [r for r in rows if r["budget"] == budget and
            (r["task"] != "MICCS" if task == "Six" else r["task"] == task)]


def summarize(task, budget, total, rows):
    pos = [r for r in rows if int(r["band"]) > 0]

    def count(key, data=pos):
        return sum(int(r[key]) for r in data)

    def amount(key):
        return sum(float(r[key]) for r in pos)

    def peak(key, data=pos):
        return max(float(r[key]) for r in data)

    n = count("n")
    loose = n - count("tight") - count("lower_viol")
    require(n > 0, "expected a positive-gain cell in every study panel")
    return dict(
        task=task, budget=budget, total=total, available=count("n", rows),
        positive=n, tight=count("tight"), loose=loose,
        lower_viol=count("lower_viol", rows), upper_viol=count("upper_viol", rows),
        max_lower_over=peak("max_lower_over", rows), max_upper_over=peak("max_upper_over", rows),
        mean_kappa=amount("sum_kappa") / n, mean_retention=amount("sum_retention") / n,
        pooled_retention=amount("sum_line") / amount("sum_hull"),
        mean_gap=(amount("sum_hull") - amount("sum_line")) / n,
        mean_slack=(amount("sum_line") - amount("sum_lower")) / n,
        mean_slack_loose=amount("sum_slack_loose") / loose if loose else "",
        mean_gap_loose=amount("sum_gap_loose") / loose if loose else "",
        max_slack=peak("max_slack"), max_gap=peak("max_gap"),
    )


def summaries(bins):
    out = []
    for row in read(HERE.parent / "four/paths.csv"):
        task, budget = row["task"], row["budget"]
        result = summarize(task, budget, int(row["classes_scored"]), select(bins, task, budget))
        require(result["available"] == int(row["four_available"]), "coverage")
        out.append(result)
    return out


def switches(task, budget, data):
    """Geometry of the H4 winner when its prediction differs from Line4."""
    line, hull, gold = data["winner"], data["pred"][:, 2], data["gold"]
    changed = line != hull
    i = np.flatnonzero(changed)
    idx = (i, hull[i])
    g = data["T"][idx] - data["H"][idx]
    l = data["T"][idx] - data["line"][idx]
    pos = g > ATOL
    return dict(
        task=task, budget=budget, queries=len(gold), switched=len(i),
        fix=int((hull[i] == gold[i]).sum()), loss=int((line[i] == gold[i]).sum()),
        both_wrong=int(np.sum((hull[i] != gold[i]) & (line[i] != gold[i]))),
        positive=int(pos.sum()), sum_gap=(g - l).sum(),
        sum_retention=(l[pos] / g[pos]).sum(),
    )


def export(task, budget, data, dest):
    mask = data["rank"] >= 0
    g = data["T"] - data["H"]
    l = data["T"] - data["line"]
    require(np.all(np.abs(g[~mask]) <= ATOL) and np.all(np.abs(l[~mask]) <= ATOL),
            "gain without fourth example")
    k, g, l = data["kappa"][mask], g[mask], l[mask]
    order = np.lexsort((l, g, k))
    fields = dict(zip(KEYS, (arr[order] for arr in (k, g, l))))
    np.savez_compressed(dest / f"{task}-{budget}.npz", **fields)
    return bands(task, budget, **fields), switches(task, budget, data)


def replay(folder, cells=None):
    bins = read(folder / "bins.csv")
    changes = read(folder / "switches.csv")
    panels = read(HERE.parent / "revision/public/inputs.csv")
    expected = read(HERE.parent / "four/line_summary.csv")
    require(len(changes) == len(panels), "panels")
    derived = []
    for h, row in zip(panels, changes):
        task, budget = h["task"], h["budget"]
        ref, = select(expected, task, budget)
        require((row["task"], row["budget"]) == (task, budget), "panel order")
        for a, b in (("queries", "n"), ("fix", "H4_vs_line_fix"), ("loss", "H4_vs_line_loss")):
            require(row[a] == ref[b], (task, budget, a))
        require(int(row["switched"]) == sum(int(row[k]) for k in ("fix", "loss", "both_wrong")),
                "switch counts")
        if cells:
            with np.load(cells / f"{task}-{budget}.npz", allow_pickle=False) as f:
                require(set(f.files) == set(KEYS), "unexpected array")
                k, g, l = (f[key] for key in KEYS)
            require(all(v.dtype == np.float64 for v in (k, g, l)), "array type")
            require(np.array_equal(np.lexsort((l, g, k)), np.arange(len(k))), "numeric order")
            derived.extend(bands(task, budget, k, g, l))
    if cells:
        compare(derived, bins)
        bins = derived
    for row in bins:
        require(int(row["lower_viol"]) == int(row["upper_viol"]) == 0, "bound violation")
        require(max(float(row[k]) for k in ("max_lower_over", "max_upper_over")) <= ATOL,
                "bound tolerance")
        if int(row["band"]):
            low, high = EDGES[int(row["band"])-1:int(row["band"])+1]
            k = float(row["sum_kappa"]) / int(row["n"])
            g, l, lb = (float(row[f"sum_{s}"]) for s in ("hull", "line", "lower"))
            margin = int(row["n"]) * ATOL
            require(low <= k <= high and lb - margin <= l <= g + margin, "bin check")
    table = summaries(bins)
    compare(table, read(folder / "summary.csv"))
    print("Panel  budget  available  positive  tight  mean_kappa  mean_retention  pooled_retention")
    for r in table:
        if r["task"] in ("Six", "MICCS"):
            print(*(round(v, 8) if isinstance(v, float) else v for v in (
                r["task"], r["budget"], r["available"], r["positive"], r["tight"],
                r["mean_kappa"], r["mean_retention"], r["pooled_retention"])))
    print("PASS", len(changes), "panels,", "individual triples" if cells else "aggregates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, help="Supplement with sorted gain triples")
    parser.add_argument("--tables", type=Path, default=HERE, help="Directory of aggregate CSVs")
    args = parser.parse_args()
    replay(args.tables, args.cells)
