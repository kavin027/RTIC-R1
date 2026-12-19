"""Paired, catalog-by-reference stratified replay from anonymous counts."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from aggregate import BUDGETS, CELLS, HERE, aggregate, read, write

SEED = 20261220
DRAWS = 10000
SELECTORS = (("S", "E"), ("T", "E"), ("T", "S"), ("S", "X"), ("T", "X"), ("X", "E"))
READOUTS = (("T", "E"), ("S", "E"), ("T", "S"))
PAIRS = [(b, a) for a, b in combinations(CELLS, 2)]


def resample(counts, cells=CELLS):
    strata = defaultdict(lambda: defaultdict(dict))
    for row in counts:
        pattern = tuple(int(row[f"{b}_{c}"]) for b in BUDGETS for c in cells)
        freq = int(row["n"])
        cell = strata[row["task"]][int(row["stratum"])]
        if pattern in cell or freq <= 0 or not set(pattern) <= {0, 1}:
            raise ValueError("Invalid or duplicate outcome count")
        cell[pattern] = freq
    rng = np.random.default_rng(SEED)
    pooled = np.zeros((DRAWS, 2, len(cells)), dtype=np.int64)
    development = []
    for task in sorted(strata):
        draws = np.zeros_like(pooled)
        rows = []
        for key in sorted(strata[task]):
            units, f = zip(*sorted(strata[task][key].items()))
            f = np.asarray(f)
            values = np.asarray(units, dtype=np.int64)
            sample = rng.multinomial(f.sum(), f/f.sum(), size=DRAWS)
            draws += (sample @ values).reshape(draws.shape)
            rows.append(np.repeat(values, f, axis=0))
        outcomes = np.vstack(rows).reshape(-1, 2, len(cells))
        if task != "MICCS":
            pooled += draws
            development.append(outcomes)
        yield task, outcomes, draws
    yield "Dev6", np.concatenate(development), pooled


def interval(y, samples):
    n = len(y)
    lo, hi = np.percentile(samples, (2.5, 97.5), method="linear") * 100 / n
    return dict(units=int(y.sum()), points=f"{100*y.mean():.8f}", lo=f"{lo:.8f}", hi=f"{hi:.8f}")


def tables(counts):
    accuracy, paired, interactions = [], [], []
    for task, obs, boot in resample(counts):
        for j, budget in enumerate(BUDGETS):
            key = dict(task=task, budget=budget, n=len(obs))
            correct = dict(zip(CELLS, obs[:, j, :].T))
            draws = dict(zip(CELLS, boot[:, j, :].T))
            for c in CELLS:
                s = interval(correct[c], draws[c])
                accuracy.append(dict(**key, method=c, correct=s["units"],
                                     accuracy=s["points"], lo=s["lo"], hi=s["hi"]))
            for a, b in PAIRS:
                y = correct[a] - correct[b]
                paired.append(dict(**key, contrast=a+"-"+b, fixes=int(sum(y > 0)),
                                   losses=int(sum(y < 0)), **interval(y, draws[a] - draws[b])))
            for a, b in SELECTORS:
                for t, e in READOUTS:
                    def interaction(d):
                        return d[a+t] - d[a+e] - d[b+t] + d[b+e]
                    y = interaction(correct)
                    interactions.append(dict(**key, selectors=a+"-"+b, readouts=t+"-"+e,
                                             **interval(y, interaction(draws))))
    return {"accuracy.csv": accuracy, "paired.csv": paired, "interaction.csv": interactions}


def check(path, rows):
    expected = [{k: str(v) for k, v in r.items()} for r in rows]
    if read(path) != expected:
        raise RuntimeError("Replay mismatch " + path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, help="Optional anonymous row directory")
    parser.add_argument("--data", type=Path, default=HERE)
    parser.add_argument("--export", type=Path, help="Write new tables instead of checking the saved tables")
    args = parser.parse_args()
    if args.rows:
        counts, diagnostics = aggregate(args.rows)
        check(args.data / "counts.csv", counts)
        check(args.data / "selection.csv", diagnostics)
        print("PASS anonymous rows reproduce all pattern counts and selector diagnostics")
    outputs = tables(read(args.data / "counts.csv"))
    if args.export:
        args.export.mkdir(exist_ok=True, parents=True)
    for name, data in outputs.items():
        if args.export:
            write(args.export / name, data)
        else:
            check(args.data / name, data)
    for r in outputs["interaction.csv"]:
        if (r["task"] in ("Dev6", "MICCS") and r["readouts"] == "T-E"
                and r["selectors"] in ("S-E", "S-X")):
            print(r["task"], r["budget"], r["selectors"], r["units"],
                  r["points"], r["lo"], r["hi"])
    print("PASS", DRAWS, "paired draws, 12 readouts, 66 pairs and 18 interactions per panel")


if __name__ == "__main__":
    main()
