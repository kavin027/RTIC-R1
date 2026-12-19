"""Regenerate anonymous stratum counts and selector diagnostics from replay rows."""
import argparse
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "revision/public/inputs.csv"
CELLS = [a + b for a in "ESTX" for b in "EST"]
BUDGETS = ("full", "cap10")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def diagnose(task, budget, z):
    gold, pred = z["gold"], z["pred"]
    n, m = len(gold), len(z["sizes"])
    valid = z["sizes"] >= 3
    eligible = n * int(valid.sum())
    chosen = z["chosen"][:, valid, :]
    multiplicity = z["multiplicity"][:, valid, :]
    flat, small = z["flat"][:, valid, :], z["small"][:, valid, :]
    limits = z["sizes"][None, valid, None]
    if not (z["cells"].tolist() == CELLS and pred.shape == (n, len(CELLS))
            and gold.shape == (n,) and 0 <= gold.min() <= gold.max() < m
            and 0 <= pred.min() <= pred.max() < m and chosen.shape == (n, valid.sum(), 6)
            and (chosen >= 0).all() and (chosen < limits).all()
            and (chosen[:, :, :1] != chosen[:, :, 1:]).all()
            and (chosen[:, :, 1:2] != chosen[:, :, 2:]).all()
            and (multiplicity >= 1).all() and (multiplicity <= limits - 2).all()
            and (multiplicity[flat] == np.broadcast_to(limits-2, flat.shape)[flat]).all()
            and (small | ~flat).all() and (chosen[:, :, 2] <= chosen[:, :, 5]).all()):
        raise ValueError(f"Invalid panel {task} {budget}")
    np.testing.assert_array_equal(multiplicity[:, :, 0] > 1, chosen[:, :, 2] != chosen[:, :, 5])
    np.testing.assert_array_equal(pred[:, 0], pred[:, 9])
    result = dict(task=task, budget=budget, n=n, pairs=n*m, eligible=eligible,
                  candidates=n*int(np.maximum(z["sizes"]-2, 0).sum()),
                  guarded=int(z["guards"].sum()))
    for i, code in enumerate("EST"):
        tie = multiplicity[:, :, i] > 1
        result[code+"_tie"] = int(tie.sum())
        result[code+"_flat"] = int(flat[:, :, i].sum())
        result[code+"_flat_tie"] = int((flat[:, :, i] & tie).sum())
        result[code+"_small"] = int(small[:, :, i].sum())
    for i, a in enumerate("ESTX"):
        for j, b in enumerate("ESTX"[:i]):
            result["same_"+b+a] = int((chosen[:, :, i+2] == chosen[:, :, j+2]).sum())
    for i, c in enumerate(CELLS):
        result["class_tie_"+c] = int(z["class_ties"][:, i].sum())
    return result


def aggregate(rows):
    counts, checks = [], []
    tasks = sorted({k["task"] for k in read(MANIFEST)})
    for task in tasks:
        outcomes = []
        for budget in BUDGETS:
            with np.load(rows / f"{task}-{budget}.npz", allow_pickle=False) as z:
                checks.append(diagnose(task, budget, z))
                if outcomes:
                    np.testing.assert_array_equal(gold, z["gold"])
                gold = z["gold"]
                outcomes.append(z["pred"] == gold[:, None])
        patterns, freq = np.unique(np.column_stack([gold, *outcomes]), axis=0, return_counts=True)
        for values, f in zip(patterns, freq):
            counts.append(dict(task=task, stratum=int(values[0]), **{
                f"{b}_{c}": int(v)
                for (b, c), v in zip(((b, c) for b in BUDGETS for c in CELLS), values[1:])
            }, n=int(f)))
    for budget in BUDGETS:
        panels = [r for r in checks if r["task"] != "MICCS" and r["budget"] == budget]
        checks.append(dict(task="Dev6", budget=budget,
                           **{k: sum(p[k] for p in panels) for k in list(panels[0])[2:]}))
    return counts, checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    counts, checks = aggregate(args.rows)
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out / "counts.csv", counts)
    write(args.out / "selection.csv", checks)
