"""Reduce local score matrices to anonymous cells and public aggregates."""

import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "revision/public/inputs.csv"
TOL = 1e-10
CUTS = (0.6, 0.7, 0.8)
BANDS = ("below_0.6", "0.6_to_0.7", "0.7_to_0.8", "at_least_0.8")
METHODS = ("T3", "C", "A")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stats(name, values):
    if not len(values):
        return {name + "_" + k: "" for k in ("min", "p05", "median", "mean")}
    low, p05, median = np.quantile(values, [0.0, 0.05, 0.5])
    return {name + "_min": low, name + "_p05": p05,
            name + "_median": median, name + "_mean": values.mean()}


def summarize(key, data):
    """Use all cells for inequalities and loss decomposition, active cells for angles."""
    g, t, c, a, k = data.T
    if not np.isfinite(data[:, :4]).all() or np.isinf(k).any():
        raise ValueError("Nonfinite gain or infinite angle factor")
    defined = np.isfinite(k)
    positive = a > TOL
    active = positive & (a - g > TOL)
    if (active & ~defined).any() or (k[defined] < 0).any() or (k[defined] > 1).any():
        raise ValueError("Invalid or missing angle on a two-partner improvement")
    # Without two directions the best gain must equal the edge gain.
    lower = np.where(defined, k * a, a)
    errors = np.maximum.reduce([np.zeros_like(g), -g, lower - g, g - t, t - c, c - a])
    row = dict(task=key[0], budget=key[1], cells=len(a), positive=positive.sum(),
               active=active.sum(), defined=defined.sum(), violations=(errors > TOL).sum(),
               max_error=errors.max(), max_bound_error=max(0.0, (lower - g).max()))
    ratios = [v[active] / a[active] for v in (g, t, c)]
    for name, v in zip(("kappa", "ga", "ta", "ca", "slack"),
                       (k[active], *ratios, ratios[0] - k[active])):
        row.update(stats(name, v))
    for name, delta in (("ca", a - c), ("ta", a - t), ("tc", c - t)):
        loss = delta > TOL
        row[name + "_losses"] = loss.sum()
        row[name + "_loss_rate"] = loss.mean()
        row[name + "_sum_loss"] = delta.sum()
        row[name + "_mean_if_loss"] = delta[loss].mean() if loss.any() else ""
    row["ca_share"] = (a - c).sum() / (a - t).sum() if (a - t).sum() > TOL else ""
    for name, v in zip(("ga", "ta", "ca"), (g, t, c)):
        row[name + "_positive_mean"] = (v[positive] / a[positive]).mean() if positive.any() else ""

    bands = []
    group = np.searchsorted(CUTS, k, side="right")
    group[~active] = -1
    group[~positive] = -2
    for j, name in enumerate(("zero", "edge") + BANDS, -2):
        use = group == j
        if not use.any():
            continue
        band = dict(task=key[0], budget=key[1], band=name, n=use.sum(),
                    violations=(errors[use] > TOL).sum(), max_error=errors[use].max())
        if j >= 0:
            band.update(kappa_mean=k[use].mean(), ga_mean=(g[use] / a[use]).mean(),
                        ta_mean=(t[use] / a[use]).mean(), ca_mean=(c[use] / a[use]).mean())
        else:
            band.update(kappa_mean="", ga_mean="", ta_mean="", ca_mean="")
        for label, delta in (("ca", a - c), ("ta", a - t), ("tc", c - t)):
            band[label + "_losses"] = (delta[use] > TOL).sum()
            band[label + "_sum_loss"] = delta[use].sum()
        bands.append(band)
    return row, bands


def counts(key, scores, gold):
    """Tabulate equality patterns. Zero denotes correct, other codes are row-local."""
    pred = scores[:, :, 2:5].argmin(axis=1)
    pattern = np.zeros_like(pred)
    for i, labels in enumerate(pred):
        seen = {gold[i]: 0}
        for j, label in enumerate(labels):
            pattern[i, j] = seen.setdefault(label, len(seen))
    rows, ns = np.unique(np.column_stack([gold, pattern]), axis=0, return_counts=True)
    return [dict(task=key[0], budget=key[1], stratum=s, T3=t, C=c, A=a, n=n)
            for (s, t, c, a), n in zip(rows, ns)]


def pool(panels):
    panels = panels.copy()
    for budget in ("full", "cap10"):
        parts = [v for (t, b), v in panels.items() if t != "MICCS" and b == budget]
        if len(parts) != 6:
            raise ValueError("Expected six benchmarks per budget")
        panels["Six", budget] = np.concatenate(parts)
    return panels


def tables(panels):
    summary, bands = [], []
    for key, data in pool(panels).items():
        row, parts = summarize(key, data)
        summary.append(row)
        bands.extend(parts)
    return summary, bands


def paired(count_rows):
    """Within-intent paired percentile intervals in manifest and stratum order."""
    rng = np.random.default_rng(20261219)
    panels = {}
    boot = {}
    for row in read(MANIFEST):
        key = row["task"], row["budget"]
        rows = [r for r in count_rows if (r["task"], r["budget"]) == key]
        values = np.array([[int(r[m]) for m in METHODS] for r in rows])
        freq = np.array([int(r["n"]) for r in rows])
        strata = np.array([int(r["stratum"]) for r in rows])
        if np.any(freq <= 0) or not np.all((values >= 0) & (values <= 3)):
            raise ValueError("Invalid count or pattern")
        panels[key] = np.repeat(values, freq, axis=0)
        draws = np.zeros((2000, 3), dtype=np.int64)
        for s in np.unique(strata):
            use = strata == s
            weights = freq[use]
            n = weights.sum()
            draws += rng.multinomial(n, weights / n, size=len(draws)) @ (values[use] == 0)
        boot[key] = draws
    rows = []
    for key, values in pool(panels).items():
        draws = boot.get(key)
        if draws is None:
            draws = sum(v for (t, b), v in boot.items() if t != "MICCS" and b == key[1])
        n = len(values)
        for i, j in ((0, 1), (1, 2), (0, 2)):
            x, y = values[:, i], values[:, j]
            fix = ((x != 0) & (y == 0)).sum()
            loss = ((x == 0) & (y != 0)).sum()
            lo, hi = np.percentile(100 * (draws[:, j] - draws[:, i]) / n, [2.5, 97.5])
            rows.append(dict(task=key[0], budget=key[1], base=METHODS[i], to=METHODS[j],
                             n=n, base_correct=(x == 0).sum(), to_correct=(y == 0).sum(),
                             switches=(x != y).sum(), fix=fix, loss=loss, net=fix - loss,
                             pp=100 * (fix - loss) / n, lo=lo, hi=hi))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New aggregate directory")
    parser.add_argument("--cells", type=Path, help="Optional offline-only anonymous NPZ")
    args = parser.parse_args()
    if args.cells and (args.cells.exists() or args.cells.suffix != ".npz"):
        parser.error("Use a new .npz file for --cells")
    args.out.mkdir(exist_ok=False, parents=True)
    panels, records = {}, []
    for row in read(MANIFEST):
        key = row["task"], row["budget"]
        with np.load(args.private / ("-".join(key) + ".npz"), allow_pickle=False) as z:
            scores, gold = z["scores"], z["gold"]
            if tuple(z["columns"]) != ("nearest", "segment", "selected", "completion",
                                        "anchored", "kappa"):
                raise ValueError("Unexpected score columns")
        records.extend(counts(key, scores, gold))
        s = scores.reshape(-1, 6)
        data = np.column_stack([s[:, :1] - s[:, 1:5], s[:, 5]])
        # No class or request identifiers, no per-query labels or coordinates.
        panels[key] = data[np.lexsort(data.T[::-1])]
    summary, bands = tables(panels)
    write(args.out / "counts.csv", records)
    write(args.out / "paired.csv", paired(records))
    write(args.out / "summary.csv", summary)
    write(args.out / "bands.csv", bands)
    if args.cells:
        args.cells.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(args.cells, **{"-".join(k): v for k, v in panels.items()})


if __name__ == "__main__":
    main()
