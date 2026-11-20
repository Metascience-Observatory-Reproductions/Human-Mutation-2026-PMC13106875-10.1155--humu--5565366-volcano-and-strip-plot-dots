"""Regenerate the plotted dots of Figure 3 (volcano plot) and Figure 5d (strip plot) with NumPy only.

One stream, NumPy's legacy generator seeded with 42, read in this order:
  draws 0-57     Figure 3 x:  uniform(-12, 12, 58)
  draws 58-115   Figure 3 y:  uniform(0, 170, 58)
  draws 116-7442 not shown in any figure of this paper's PDF that this repository could match
  then, for each of the 6 genes and each of its 3 states (18 groups):
     lognormal(log(mean), 0.6, 40)        the expression of 40 cells   (Figure 5d y)
     uniform(-0.18, 0.18, 40) + state     the horizontal jitter        (Figure 5d x)

Published values are the dot positions read from the article PDF by extract_figure_points.py.
A dot position has no printed digits, so the comparison tolerance is 0.01 pt of the PDF page
(the dots are 1.2 pt and 2.6 pt wide), converted to axis units with each axis' own scale.
Writes compare.csv and generated_without_dot.csv; exits non-zero unless every claimed value is
reproduced. Figure 3 dots 1-7 (round numbers) are not claimed; see checks.py.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Human-Mutation-2026-PMC13106875-10.1155--humu--5565366-volcano-and-strip-plot-dots.csv"
TOL_PT = 0.01
FIRST_GENERATED_DOT = 8          # Figure 3: dots 1-7 are not draws (checks.py, item 2)
GENES = ["ACAP3", "C1orf159", "CCNL2", "HES4", "LINC01409", "UBE2J2"]
MEANS = [[3.5, 5, 2], [2, 4.5, 1.5], [2.5, 4, 2], [0.5, 3.5, 1], [1.5, 3, 1], [1, 3.5, 0.8]]   # [gene][state - 1]
SIGMA = 0.6
JITTER = 0.18


def generate():
    rs = np.random.RandomState(42)
    fig3_x = rs.uniform(-12, 12, 58)
    fig3_y = rs.uniform(0, 170, 58)
    rs.random_sample(7443 - 116)
    groups = {}
    for g, gene in enumerate(GENES):
        for s in (1, 2, 3):
            expr = rs.lognormal(np.log(MEANS[g][s - 1]), SIGMA, 40)
            x = s + rs.uniform(-JITTER, JITTER, 40)
            groups[(gene, f"State {s}")] = (x, expr)
    return fig3_x, fig3_y, groups


def fmt_diff(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    pts = list(csv.DictReader(open(POINTS, encoding="utf-8")))
    fig3 = [r for r in pts if r["figure"] == "Figure 3"]
    fig5 = [r for r in pts if r["figure"] == "Figure 5d"]
    gx, gy, groups = generate()
    out, extra, worst = [], [], {"Figure 3 x": 0, "Figure 3 y": 0, "Figure 5d x": 0, "Figure 5d y": 0}
    n_ok = n_bad = 0
    header = ["figure", "panel", "group", "dot", "draw", "x_published", "x_generated", "x_diff",
              "y_published", "y_generated", "y_diff"]

    # pt per axis unit, from the extracted dots themselves (each axis is linear in its PDF coordinate)
    def scale(rows, key, pt, f=lambda v: v):
        return abs(np.polyfit([f(float(r[key])) for r in rows], [float(r[pt]) for r in rows], 1)[0])

    s3x, s3y = scale(fig3, "x", "x_pt"), scale(fig3, "y", "y_pt")
    s5x = scale(fig5, "x", "x_pt")
    s5y = {g: scale([r for r in fig5 if r["panel"] == g], "y", "y_pt", np.log10) for g in GENES}   # pt per decade

    # ---- Figure 3: dot k is draw k of x and draw 58 + k of y
    for r in fig3:
        k = int(r["dot"])
        if k < FIRST_GENERATED_DOT:
            continue
        px, py = float(r["x"]), float(r["y"])
        ex, ey = gx[k - 1], gy[k - 1]
        okx, oky = int(abs(px - ex) * s3x <= TOL_PT), int(abs(py - ey) * s3y <= TOL_PT)
        worst["Figure 3 x"] = max(worst["Figure 3 x"], abs(px - ex) * s3x)
        worst["Figure 3 y"] = max(worst["Figure 3 y"], abs(py - ey) * s3y)
        n_ok += okx + oky
        n_bad += 2 - okx - oky
        out.append([r["figure"], r["panel"], r["group"], k, k, px, repr(float(ex)), fmt_diff(px - ex),
                    py, repr(float(ey)), fmt_diff(py - ey)])

    # ---- Figure 5d: published dots of a group are, in drawing order, a subsequence of its 40 draws
    for (gene, state), (gxs, gys) in groups.items():
        pub = [r for r in fig5 if r["panel"] == gene and r["group"] == state]
        j, used = 0, []
        for r in pub:
            py = float(r["y"])
            while j < 40 and abs(np.log10(py) - np.log10(gys[j])) * s5y[gene] > TOL_PT:
                j += 1
            if j == 40:                       # no later draw fits this dot
                n_bad += 2
                out.append([r["figure"], gene, state, r["dot"], "", float(r["x"]), "", "", py, "", ""])
                j = used[-1] + 1 if used else 0
                continue
            px = float(r["x"])
            okx = int(abs(px - gxs[j]) * s5x <= TOL_PT)
            worst["Figure 5d x"] = max(worst["Figure 5d x"], abs(px - gxs[j]) * s5x)
            worst["Figure 5d y"] = max(worst["Figure 5d y"], abs(np.log10(py) - np.log10(gys[j])) * s5y[gene])
            n_ok += 1 + okx
            n_bad += 1 - okx
            out.append([r["figure"], gene, state, r["dot"], j + 1, px, repr(float(gxs[j])), fmt_diff(px - gxs[j]),
                        py, repr(float(gys[j])), fmt_diff(py - gys[j])])
            used.append(j)
            j += 1
        for k in sorted(set(range(40)) - set(used)):
            extra.append([gene, state, k + 1, repr(float(gxs[k])), repr(float(gys[k]))])

    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(out)
    with open(HERE / "generated_without_dot.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["panel", "group", "draw", "x_generated", "y_generated"])
        w.writerows(extra)

    for k, v in worst.items():
        print(f"largest difference, {k}: {v:.4f} pt")
    print(f"{len(extra)} generated Figure 5d draws have no dot of their own (generated_without_dot.csv; checks.py, item 5)")
    total = n_ok + n_bad
    print(f"{n_ok} of {total} plotted coordinates reproduced within {TOL_PT} pt "
          f"(Figure 3: dots 8-58, x and y; Figure 5d: all {len(fig5)} dots, x and y)")
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == "__main__":
    main()
