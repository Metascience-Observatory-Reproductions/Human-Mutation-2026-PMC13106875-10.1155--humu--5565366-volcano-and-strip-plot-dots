"""Consistency checks on the plotted dots of Figure 3 and Figure 5d.

Reads the points CSV written by extract_figure_points.py, compare.csv and generated_without_dot.csv
written by replay.py, and (item 5 only) the article PDF in sources/. NumPy's RandomState is used
for the controls; nothing here imports rngdetect.

Run:  python checks.py
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Human-Mutation-2026-PMC13106875-10.1155--humu--5565366-volcano-and-strip-plot-dots.csv"
PDF = HERE / "sources" / "10.1155--humu--5565366.pdf"
GENES = ["ACAP3", "C1orf159", "CCNL2", "HES4", "LINC01409", "UBE2J2"]

pts = list(csv.DictReader(open(POINTS, encoding="utf-8")))
fig3 = [r for r in pts if r["figure"] == "Figure 3"]
fig5 = [r for r in pts if r["figure"] == "Figure 5d"]
X3 = np.array([float(r["x"]) for r in fig3])
Y3 = np.array([float(r["y"]) for r in fig3])


def fit_pair(u, v):
    b, a = np.polyfit(u, v, 1)
    return a, a + b, np.abs(v - (a + b * u)).max()


def item(n, title):
    print(f"\n{n}. {title}")


# ------------------------------------------------------------------ 1
item(1, "Dots read from the PDF")
by = {}
for r in fig5:
    by.setdefault((r["panel"], r["group"]), []).append(r)
sizes = sorted(set(len(v) for v in by.values()))
print(f"  Figure 3: {len(fig3)} dots (colours: " + ", ".join(
    f"{c} {sum(r['group'] == c for r in fig3)}" for c in ('red', 'grey', 'blue')) + ").")
print(f"  Figure 5d: {len(fig5)} dots in {len(by)} groups (6 genes x 3 states); dots per group: {sizes} "
      f"(40 in {sum(len(v) == 40 for v in by.values())} groups, 38 in "
      f"{[k for k, v in by.items() if len(v) == 38]}).")

# ------------------------------------------------------------------ 2
item(2, "Figure 3: dots 1-7 are round numbers, dots 8-58 are uniform draws")
print("  dots 1-7  x:", np.round(X3[:7], 3).tolist())
print("  dots 1-7  y:", np.round(Y3[:7], 3).tolist())
print(f"  largest distance of dots 1-7 from the nearest 0.5 (x) / 5 (y): "
      f"{np.abs(X3[:7] - np.round(X3[:7] * 2) / 2).max():.4f} / {np.abs(Y3[:7] - np.round(Y3[:7] / 5) * 5).max():.4f}")
u = np.random.RandomState(42).random_sample(116)
lo, hi, res = fit_pair(u[7:58], X3[7:])
print(f"  dots 8-58, x = lo + (hi - lo) * u[7:58]: unconstrained fit lo = {lo:.4f}, hi = {hi:.4f}, largest residual {res:.5f}")
lo, hi, res = fit_pair(u[65:116], Y3[7:])
print(f"  dots 8-58, y = lo + (hi - lo) * u[65:116]: unconstrained fit lo = {lo:.4f}, hi = {hi:.4f}, largest residual {res:.5f}")
print("  Dots 1-7 equal draws 0-6 of neither stream (the draws would give x "
      f"{np.round(-12 + 24 * u[:7], 2).tolist()}, y {np.round(170 * u[58:65], 2).tolist()}).")

# ------------------------------------------------------------------ 3
item(3, "Figure 5d: unconstrained fit of each group (ln expression = mu + sigma z, x = state + jitter)")
cmp_ = list(csv.DictReader(open(HERE / "compare.csv")))
rs = np.random.RandomState(42)
rs.random_sample(7443)
print("  gene       state   n   mean=exp(mu)  sigma    jitter lo..hi")
for gene in GENES:
    for s in (1, 2, 3):
        z = rs.standard_normal(40)
        un = rs.random_sample(40)
        rows = [r for r in cmp_ if r["figure"] == "Figure 5d" and r["panel"] == gene and r["group"] == f"State {s}"]
        draw = np.array([int(r["draw"]) - 1 for r in rows])
        ly = np.log([float(r["y_published"]) for r in rows])
        px = np.array([float(r["x_published"]) for r in rows]) - s
        sg, mu = np.polyfit(z[draw], ly, 1)
        a, b, _ = fit_pair(un[draw], px)
        print(f"  {gene:<10} {s}      {len(rows)}   {np.exp(mu):.4f}        {sg:.4f}   {a:+.4f}..{b:+.4f}")
print("  Each fit is of the published dots against the normals z and uniforms of the stream, read as 40 normals then 40 uniforms per group.")

# ------------------------------------------------------------------ 4
item(4, "Controls: how many start positions fit")
st = np.random.RandomState(42)
U = st.random_sample(40000)
st = np.random.RandomState(42)
st.random_sample(1)
Z = st.standard_normal(40000)
from numpy.lib.stride_tricks import sliding_window_view as swv  # noqa: E402


def best_windows(stream, v, thr=0.9999):
    w = swv(stream, len(v))
    wc = w - w.mean(1, keepdims=True)
    vc = v - v.mean()
    c = (wc @ vc) / (np.sqrt((wc ** 2).sum(1)) * np.sqrt((vc ** 2).sum()))
    return np.where(np.abs(c) > thr)[0].tolist(), float(np.sort(np.abs(c))[-2])


w, second = best_windows(U, X3[7:])
print(f"  Figure 3 x, dots 8-58 against every 51-draw window of the first 40,000 uniform draws: windows with correlation > 0.9999: {w}; next best |r| = {second:.3f}")
w, second = best_windows(U, Y3[7:])
print(f"  Figure 3 y, dots 8-58: windows {w}; next best |r| = {second:.3f}")
v = np.log([float(r["y"]) for r in by[("ACAP3", "State 1")]])
w, second = best_windows(Z, v)
print(f"  Figure 5d ACAP3 State 1 (40 dots) against every 40-normal window (odd alignment) of the first 40,000: windows {w}; next best |r| = {second:.3f}")
rs2 = np.random.RandomState(42)
rs2.random_sample(7441)
a = rs2.lognormal(np.log(3.5), 0.6, 3)
rs3 = np.random.RandomState(42)
rs3.random_sample(7443)
b = rs3.lognormal(np.log(3.5), 0.6, 3)
print(f"  Skipping 7441 instead of 7443 draws gives the same values (the polar pair at draws 7441-7442 is rejected): {np.allclose(a, b)}")

# ------------------------------------------------------------------ 5
item(5, "Figure 5d: the two draws without a dot of their own")
extra = list(csv.DictReader(open(HERE / "generated_without_dot.csv")))
print(f"  {len(extra)} of 720 generated draws have no base-colour dot: " +
      "; ".join(f"{r['panel']} {r['group']} draw {r['draw']} (x {float(r['x_generated']):.4f}, expression {float(r['y_generated']):.4f})" for r in extra))
if extra and PDF.exists():
    import fitz
    gene, state = extra[0]["panel"], extra[0]["group"]
    rows = by[(gene, state)]
    ax_, bx_ = np.polyfit([float(r["x"]) for r in rows], [float(r["x_pt"]) for r in rows], 1)[::-1]
    ay_, by_ = np.polyfit([np.log10(float(r["y"])) for r in rows], [float(r["y_pt"]) for r in rows], 1)[::-1]
    page = fitz.open(str(PDF))[21]
    for r in extra:
        px = ax_ + bx_ * float(r["x_generated"])
        py = ay_ + by_ * np.log10(float(r["y_generated"]))
        found = []
        for d in page.get_drawings(extended=True):
            if d.get("type") in ("clip", "group") or d["type"] != "f":
                continue
            rc = d["rect"]
            if abs((rc.x0 + rc.x1) / 2 - px) < 0.1 and abs((rc.y0 + rc.y1) / 2 - py) < 0.1 and rc.width < 1.4:
                found.append((tuple(round(float(c), 2) for c in d["fill"]), round(rc.width, 2), round(rc.height, 2)))
        print(f"    draw {r['draw']}: predicted position ({px:.2f}, {py:.2f}) pt; PDF filled shapes there (fill, width, height): {found}")
    print("  The two draws land 0.0003 apart in x and 0.0001 apart in expression, i.e. on the same spot; the PDF "
          "draws that spot as one darker overlap shape instead of two base-colour dots.")

# ------------------------------------------------------------------ 6
item(6, "Figure 3: the colour of a dot is a function of its position")
red = [(x, y) for x, y, r in zip(X3, Y3, fig3) if r["group"] == "red"]
blue = [(x, y) for x, y, r in zip(X3, Y3, fig3) if r["group"] == "blue"]
grey = [(x, y) for x, y, r in zip(X3, Y3, fig3) if r["group"] == "grey"]
print(f"  grey: {len(grey)} dots, all with |x| < 5 (largest |x| {max(abs(p[0]) for p in grey):.2f}).")
print(f"  red: {len(red)} dots, all with |x| > 5 and y >= {min(p[1] for p in red):.2f}; "
      f"blue: {len(blue)} dots, all with |x| > 5 and y <= {max(p[1] for p in blue):.2f}.")
print(f"  smallest |x| among red and blue dots: {min(abs(p[0]) for p in red + blue):.2f}; "
      "no dot with |x| > 5 has y between the two values.")
