"""Rebuild the accuracy, macro recall, paired contrasts and intervals of Table 20.

Only NumPy and the adjacent aggregate files are required. Raw timing replay
is available separately in the manuscript supplement.
"""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ("T3", "B4", "Line4", "H4")
BUDGETS = ("full", "cap10")


def records(file):
    with (HERE/file).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify(record, **values):
    for key, v in values.items():
        if not np.isclose(float(record[key]), v, atol=1e-8, rtol=0):
            raise ValueError((record["task"], record["budget"], key, record[key], v))


def panel(group, rng):
    flags = np.array([[int(r[k]) for k in NAMES] for r in group])
    n = np.array([int(r["n"]) for r in group])
    y = np.array([int(r["stratum"]) for r in group])
    assert np.all(n > 0) and np.all((flags == 0) | (flags == 1))
    hits = np.repeat(flags, n, axis=0)
    strata = np.repeat(y, n)
    recalls = []
    boot = np.zeros((2000, 3), dtype=int)
    for cl in np.unique(strata):
        h = hits[strata == cl]
        recalls.append(h.mean(axis=0))
        # Preserve the locked ordering of the three primary readouts.
        # Line4 is a post hoc diagnostic and never enters this resampling.
        values, freq = np.unique(h[:, [0, 1, 3]], axis=0, return_counts=True)
        boot += rng.multinomial(len(h), freq / len(h), size=len(boot)) @ values
    return hits, np.mean(recalls, axis=0) * 100, boot


def replay():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    rng = np.random.default_rng(20261219)
    panels = {}
    counts = records("counts.csv")
    for row in records("../revision/public/inputs.csv"):
        key = row["task"], row["budget"]
        group = [c for c in counts if (c["task"], c["budget"]) == key]
        panels[key] = panel(group, rng)
    assert len(panels) == 14 and sum(len(v[0]) for v in panels.values()) == 28442
    for b in BUDGETS:
        entries = [v for (t, budget), v in panels.items() if budget == b and t != "MICCS"]
        assert len(entries) == 6
        flags, mr, boot = zip(*entries)
        panels["Six", b] = np.vstack(flags), np.mean(mr, axis=0), sum(boot)

    def index(file, extra=()):
        return {tuple(r[k] for k in ("task", "budget") + extra): r for r in records(file)}

    earlier = index("scores.csv", ("method",))
    pairs = index("paired.csv", ("base", "to"))
    lines = index("line_summary.csv")
    path = index("paths.csv")
    stats = {}
    for key, (hits, mr, boot) in panels.items():
        n = len(hits)
        correct = hits.sum(axis=0)
        acc = 100 * correct / n
        for j in [0, 1, 3]:
            verify(earlier[key + (NAMES[j],)], n=n, correct=correct[j], acc_pct=acc[j], macro_pct=mr[j])
        pairs_out = []
        for i, j in [(0, 1), (1, 3), (2, 3), (0, 3)]:
            delta = hits[:, j] - hits[:, i]
            fix, loss = int((delta == 1).sum()), int((delta == -1).sum())
            pairs_out.append((fix, loss))
            if i == 2:
                verify(lines[key], n=n, line_correct=correct[2], line_acc=acc[2], line_macro=mr[2],
                       line_vs_B4=correct[2]-correct[1], H4_vs_line_fix=fix, H4_vs_line_loss=loss,
                       H4_vs_line_net=fix-loss, H4_vs_line_macro=mr[3]-mr[2])
            else:
                ci = np.percentile(100 * (boot[:, min(j, 2)] - boot[:, i]) / n, [2.5, 97.5])
                verify(pairs[key + (NAMES[i], NAMES[j])], n=n, fix=fix, loss=loss, net=fix-loss,
                       pp=100*(fix-loss)/n, lo=ci[0], hi=ci[1], delta_macro=mr[j]-mr[i])
        contrast = 100 * (correct[3] - 2*correct[1] + correct[0]) / n
        lo, hi = np.percentile(100 * (boot[:, 2] - 2*boot[:, 1] + boot[:, 0]) / n, [2.5, 97.5])
        seq = hits[:, [0, 1, 3]] @ [4, 2, 1]
        verify(path[key], queries=n, interior_minus_reselection_pp=contrast, diff_lo=lo, diff_hi=hi,
               **{"path_"+format(i, "03b"): (seq == i).sum() for i in range(8)})
        stats[key] = acc, mr, pairs_out, (contrast, lo, hi)
    print("Panel Budget  T3  B4  Line4  H4 (Acc/MR) | T3->B4  B4->H4  Line4->H4 (fix/loss)")
    for t in ("Six", "MICCS"):
        for b in BUDGETS:
            acc, mr, pairs_out, _ = stats[t, b]
            print(t, b, *(f"{a:.2f}/{r:.2f}" for a, r in zip(acc, mr)),
                  "|", *(f"{f}/{l}" for f, l in pairs_out[:3]))
    print("PASS 14 panels, paired gains and stratified intervals, including the gain contrast.")
    return stats


if __name__ == "__main__":
    replay()
