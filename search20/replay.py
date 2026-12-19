"""Reconcile aggregate coverage, scores and decisions without original vectors."""

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
MANIFEST = CODE / "revision/public/inputs.csv"
METHODS = ("R1", "C", "A", "Exact")
TOL = 1.0e-10
STATS = (
    "triples",
    "duplicate",
    "legacy_skip",
    "skip_distinct",
    "guarded",
    "guarded_distinct",
    "thin_distinct",
    "near_det_distinct",
    "guarded_A",
    "guarded_Exact",
)
MINIMA = ("min_side2", "min_det", "min_relative")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def rows():
    for row in read(MANIFEST):
        yield row["task"], row["budget"]


def verify():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    audit = read(HERE / "panels.csv")
    scores = read(HERE / "scores.csv")
    decisions = read(HERE / "decisions.csv")
    order = list(rows())
    for table in (audit, decisions):
        assert [(r["task"], r["budget"]) for r in table] == order
    methods = METHODS + ("A19",)
    assert [(r["task"], r["budget"], r["method"]) for r in scores] == [
        (*k, m) for k in order for m in methods
    ]
    count = {(r["task"], r["budget"]): r for r in read(CODE / "anchor19/summary.csv")}
    for i, (a, d) in enumerate(zip(audit, decisions)):
        task, budget = order[i]
        n, m, flagged = (int(a[k]) for k in ("n", "classes", "flagged"))
        assert 0 <= flagged <= m
        assert int(a["cells"]) == n * m == int(count[task, budget]["cells"])
        assert int(a["rescored"]) + int(a["reused"]) == n * m
        expected = n * m if budget == "cap10" else n * flagged + 2 * (m - flagged)
        assert int(a["rescored"]) == expected
        assert int(a["triples"]) * n == int(a["evaluations"])
        assert 0 < int(a["literal_evaluations"]) <= int(a["evaluations"])
        assert int(a["guarded_Exact"]) == n * int(a["guarded"]) >= int(a["guarded_A"])
        assert a["duplicate"] == a["guarded"] == a["legacy_skip"]
        assert all(
            int(a[k]) == 0
            for k in ("skip_distinct", "guarded_distinct", "thin_distinct", "near_det_distinct")
        )
        assert float(a["min_side2"]) > 1e-12 and float(a["min_det"]) > 1e-12
        assert float(a["min_relative"]) > 1e-4
        assert len(a["score_sha256"]) == 64 and int(a["score_sha256"], 16) > 0
        for r in scores[5 * i : 5 * i + 5]:
            method = r["method"]
            tested = int(a["rescored"]) if method in ("A", "Exact") else n * m
            assert int(r["tested"]) == tested
            assert 0 <= int(r["changed"]) <= tested
            if method != "A19":
                assert int(r["changed"]) == 0 and float(r["max_abs"]) == 0.0
            assert 0 <= float(r["max_abs"]) <= 1e-12
            for key in (
                "label_changes",
                "above_tol",
                "old_ties",
                "new_ties",
                "old_near",
                "new_near",
            ):
                assert int(r[key]) == 0, (task, budget, method, key)
            assert TOL < float(r["min_gap"]) < math.inf
            assert TOL < float(r["old_min_gap"]) < math.inf
        assert int(d["certified"]) <= n and int(d["false_C"]) == 0
        assert int(d["certified_vs_Exact"]) <= int(d["R1_vs_Exact"]) <= n
        if (task, budget) == ("MICCS", "cap10"):
            assert (int(d["H4_fixes"]), int(d["H4_losses"])) == (222, 104)

    totals = {
        k: sum(int(a[k]) for a in audit)
        for k in (
            "n",
            "cells",
            "triples",
            "legacy_skip",
            "flagged",
            "guarded_A",
            "guarded_Exact",
            "rescored",
            "reused",
            "evaluations",
            "literal_evaluations",
        )
    }
    assert tuple(totals.values()) == (
        28442,
        957478,
        82016443,
        1017,
        9,
        31824,
        2461020,
        500879,
        456599,
        186545841437,
        6288397392,
    )
    switches = {
        k: sum(int(d[k]) for d in decisions)
        for k in ("certified", "false_C", "R1_vs_Exact", "certified_vs_Exact")
    }
    assert tuple(switches.values()) == (28320, 0, 372, 366)
    print(totals)
    print(switches)
    for method in methods:
        rs = [r for r in scores if r["method"] == method]
        print(
            method,
            "max abs",
            max(float(r["max_abs"]) for r in rs),
            "min winner gap",
            min(float(r["min_gap"]) for r in rs),
            "changed labels",
            sum(int(r["label_changes"]) for r in rs),
        )


if __name__ == "__main__":
    verify()
