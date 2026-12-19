"""Check public aggregates or recompute angle and loss tables from anonymous cells."""

import argparse
from pathlib import Path

import numpy as np

from aggregate import BANDS, HERE, MANIFEST, TOL, paired, read, tables


def match(saved, regenerated):
    if len(saved) != len(regenerated):
        raise ValueError("Row count mismatch")
    for old, new in zip(saved, regenerated):
        if old.keys() != new.keys():
            raise ValueError("Column mismatch")
        for name, value in new.items():
            if isinstance(value, (float, np.floating)):
                equal = np.isclose(float(old[name]), value, rtol=1e-12, atol=1e-14)
            else:
                equal = old[name] == str(value)
            if not equal:
                raise ValueError((old["task"], old["budget"], name, old[name], value))


def check_bands(row, bands):
    n = int(row["cells"])
    active = [v for v in bands if v["band"] in BANDS]
    n_active = sum(int(v["n"]) for v in active)
    n_zero = sum(int(v["n"]) for v in bands if v["band"] == "zero")
    if int(row["violations"]) or any(int(v["violations"]) for v in bands):
        raise ValueError("Numerical violation")
    if not (0 <= float(row["max_bound_error"]) <= float(row["max_error"]) <= TOL):
        raise ValueError("Invalid discrepancy")
    if not (sum(int(v["n"]) for v in bands) == n == int(row["defined"])
            and int(row["positive"]) == n - n_zero and int(row["active"]) == n_active):
        raise ValueError("Coverage mismatch")
    if float(row["max_error"]) != max(float(v["max_error"]) for v in bands):
        raise ValueError("Maximum discrepancy mismatch")
    means = {}
    for label in ("kappa", "ga", "ta", "ca"):
        name = label + "_mean"
        means[label] = sum(int(v["n"]) * float(v[name]) for v in active) / n_active
        np.testing.assert_allclose(float(row[name]), means[label], rtol=1e-12)
    np.testing.assert_allclose(float(row["slack_mean"]), means["ga"] - means["kappa"])
    if not (means["kappa"] <= means["ga"] <= means["ta"] <= means["ca"] + TOL):
        raise ValueError("Mean ordering mismatch")
    for label in ("ca", "ta", "tc"):
        losses = sum(int(v[label + "_losses"]) for v in bands)
        if losses != int(row[label + "_losses"]):
            raise ValueError("Loss count mismatch")
        np.testing.assert_allclose(float(row[label + "_loss_rate"]), losses / n)
        summed = sum(float(v[label + "_sum_loss"]) for v in bands)
        np.testing.assert_allclose(float(row[label + "_sum_loss"]), summed, atol=1e-13)
    total = float(row["ta_sum_loss"])
    second = float(row["ca_sum_loss"])
    np.testing.assert_allclose(total, second + float(row["tc_sum_loss"]), atol=1e-13)
    if total > TOL:
        np.testing.assert_allclose(float(row["ca_share"]), second / total)


def replay(cells=None):
    summary = read(HERE / "summary.csv")
    bands = read(HERE / "bands.csv")
    counts = read(HERE / "counts.csv")
    decisions = paired(counts)
    match(read(HERE / "paired.csv"), decisions)
    keys = [(h["task"], h["budget"]) for h in read(MANIFEST)]
    pooled = [("Six", b) for b in ("full", "cap10")]
    expected = keys + pooled
    if len(keys) != 14 or [(r["task"], r["budget"]) for r in summary] != expected:
        raise ValueError("Panel count or ordering mismatch")
    t3 = {(r["task"], r["budget"]): (int(r["n"]), int(r["correct"]))
          for r in read(HERE.parent / "four/scores.csv") if r["method"] == "T3"}
    for r in decisions:
        key = r["task"], r["budget"]
        if r["base"] == "T3" and (r["n"], r["base_correct"]) != t3[key]:
            raise ValueError("Disagreement with the earlier T3 counts")
    for key, row in zip(expected, summary):
        parts = [v for v in bands if (v["task"], v["budget"]) == key]
        check_bands(row, parts)
    if cells is not None:
        with np.load(cells, allow_pickle=False) as z:
            if set(z.files) != {"-".join(k) for k in keys}:
                raise ValueError("Unexpected or missing panel")
            panels = {k: z["-".join(k)] for k in keys}
        regenerated, groups = tables(panels)
        match(summary, regenerated)
        match(bands, groups)
        print("PASS per-cell inequalities, order statistics and angle groups")
    print("Panel Budget Cells Active Median kappa Median G/A Median slack Sum(A-C)/Sum(A-T)")
    for key in pooled + [("MICCS", b) for b in ("full", "cap10")]:
        row = summary[expected.index(key)]
        print(*key, row["cells"], row["active"],
              *(f"{float(row[name]):.6f}" for name in
                ("kappa_median", "ga_median", "slack_median", "ca_share")))
    print("PASS aggregate counts, means, paired changes and intervals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, help="Optional anonymous supplement cells.npz")
    replay(parser.parse_args().cells)
