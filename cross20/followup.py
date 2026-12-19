"""Replay the post hoc E-then-S tie control Y from aggregate counts."""
import argparse
from pathlib import Path

import numpy as np

from aggregate import BUDGETS, HERE, MANIFEST, read, write
from replay import check, interval, resample

FOUR = ["EE", "SE", "ST", "YT"]


def reduce_rows(root):
    data, rates = [], []
    for task in sorted({r["task"] for r in read(MANIFEST)}):
        blocks = []
        for b in BUDGETS:
            name = f"{task}-{b}.npz"
            with np.load(root / "rows" / name) as z, np.load(root / "tie" / name) as other:
                y, yt, pred = other["Y"], other["YT"], z["pred"]
                if blocks:
                    np.testing.assert_array_equal(gold, z["gold"])
                gold = z["gold"]
                sizes = z["sizes"]
                if yt.shape != gold.shape or yt.min() < 0 or yt.max() >= len(sizes):
                    raise ValueError("Invalid tie predictions")
                blocks.append(np.column_stack([pred[:, [0, 3, 5]], yt]) == gold[:, None])
                valid = sizes >= 3
                u = z["chosen"][:, valid, :]
                tie = z["multiplicity"][:, valid, 0] > 1
                same = y[:, valid] == u[:, :, 3]
                if (np.any(y[:, valid] < u[:, :, 2]) or np.any(y[:, valid] > u[:, :, 5])
                        or np.any(y[:, valid, None] == u[:, :, :2])
                        or np.any((~same) & (u[:, :, 2] == u[:, :, 3]))):
                    raise ValueError("Y outside E minimizer range or incompatible with S")
                rates.append(dict(task=task, budget=b, eligible=tie.size, S_in_E=int(same.sum()),
                                  tied=int(tie.sum()), S_in_tied_E=int((same & tie).sum()),
                                  unique=int((~tie).sum()), S_is_unique_E=int((same & ~tie).sum())))
        keys, freq = np.unique(np.column_stack([gold, *blocks]), axis=0, return_counts=True)
        for key, n in zip(keys, freq):
            fields = [f"{b}_{c}" for b in BUDGETS for c in FOUR]
            data.append(dict(task=task, stratum=int(key[0]), **dict(zip(fields, map(int, key[1:]))), n=int(n)))
    for b in BUDGETS:
        dev = [r for r in rates if r["task"] != "MICCS" and r["budget"] == b]
        rates.append(dict(task="Dev6", budget=b,
                          **{k: sum(r[k] for r in dev) for k in list(dev[0])[2:]}))
    return data, rates


def compare(counts):
    table = []
    for task, obs, boot in resample(counts, FOUR):
        for j, b in enumerate(BUDGETS):
            for name, coeff in [("YT", [0, 0, 0, 1]), ("ST-YT", [0, 0, 1, -1]),
                                ("YT-EE", [-1, 0, 0, 1]), ("ST-SE-YT+EE", [1, -1, 1, -1])]:
                y = obs[:, j, :] @ coeff
                paired = name in ("ST-YT", "YT-EE")
                table.append(dict(task=task, budget=b, n=len(y), contrast=name,
                                  fixes=int((y > 0).sum()) if paired else "",
                                  losses=int((y < 0).sum()) if paired else "",
                                  **interval(y, boot[:, j, :] @ coeff)))
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="Directory containing rows/ and tie/")
    p.add_argument("--export", type=Path, help="Create new tables from --root")
    args = p.parse_args()
    if args.export and not args.root:
        p.error("--export requires --root")
    if args.root:
        counts, inclusion = reduce_rows(args.root)
        if args.export:
            args.export.mkdir(parents=True, exist_ok=True)
        for name, table in (("tie_counts.csv", counts), ("inclusion.csv", inclusion)):
            if args.export:
                write(args.export / name, table)
            else:
                check(HERE / name, table)
    else:
        counts = read(HERE / "tie_counts.csv")
    results = compare(counts)
    if args.export:
        write(args.export / "followup.csv", results)
    else:
        check(HERE / "followup.csv", results)
    for r in results:
        if r["task"] in ("Dev6", "MICCS") and r["contrast"] == "ST-SE-YT+EE":
            print(r["task"], r["budget"], r["units"], r["points"], r["lo"], r["hi"])
    print("PASS E selector with sequential tie break")


if __name__ == "__main__":
    main()
