"""Read the plotted dots of two figures out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.1155--humu--5565366.pdf (open access, not redistributed with this repository).
Writes the CSV file every other script of this repository reads:

  Human-Mutation-2026-PMC13106875-10.1155--humu--5565366-volcano-and-strip-plot-dots.csv
      one row per plotted dot: figure, panel, group, dot number in drawing order, PDF x and y
      coordinates (pt), and the values read off the axes

Figures
  Figure 3 (PDF page 13): the "Volcano plot (stromal-1 modules)", 58 coloured dots. x axis
      "Average log2 (fold change)", y axis "-log10 (Adj. P-value)", both linear.
  Figure 5d (PDF page 22): six panels (genes ACAP3 ... UBE2J2) of a strip plot of "Expression"
      (logarithmic axis, ticks 0.1, 1.0, 10.0) against "State" (1, 2, 3); 40 dots per gene and state.

How it works. Each dot is a filled circle drawn as Bezier curves. The centre is found by fitting
a circle of the dot's known radius to the points on its outline, which also works when
overlapping dots were flattened into partly covered shapes (Figure 5d). The darker "lens" pieces
that PDF flattening leaves where two dots overlap are not dots and are skipped (they have a
different fill colour from the dots of the state). Axes are calibrated from the tick marks (short
lines next to a numeric label). Dots are kept in the order in which the PDF draws them, which is
the row order of the plotted data.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1155--humu--5565366.pdf"
OUT = HERE / "Human-Mutation-2026-PMC13106875-10.1155--humu--5565366-volcano-and-strip-plot-dots.csv"

GENES = ["ACAP3", "C1orf159", "CCNL2", "HES4", "LINC01409", "UBE2J2"]
VOLCANO_CLASS = {(0.88, 0.32, 0.32): "red", (0.73, 0.73, 0.73): "grey", (0.27, 0.57, 0.76): "blue"}
STATE_FILL = {(0.93, 0.37, 0.38): 1, (0.51, 0.78, 0.5): 2, (0.44, 0.65, 0.81): 3}   # base colours of the 3 states
R_DOT = 0.5805   # radius of a Figure 5d dot in pt


def paths(page):
    out = []
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        out.append(d)
    return out


def outline_points(d, per_curve=3):
    """Points on the outline of a path: curve end points plus points inside each curve."""
    pts = []
    for it in d["items"]:
        if it[0] != "c":
            continue
        p1, c1, c2, p2 = [np.array([q.x, q.y]) for q in it[1:5]]
        for t in np.linspace(0, 1, per_curve + 1):
            pts.append((1 - t) ** 3 * p1 + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * p2)
    return np.array(pts)


def centre_of_known_radius(pts, r):
    """Centre of the circle of radius r through most of pts (RANSAC over pairs, then least squares)."""
    best, best_n = None, -1
    n = len(pts)
    for i in range(0, n, 2):
        for j in range(i + 1, n, 2):
            p, q = pts[i], pts[j]
            m, dvec = (p + q) / 2, q - p
            dist = np.hypot(*dvec)
            if dist < 0.2 * r or dist > 2 * r:
                continue
            h = np.sqrt(max(r * r - dist * dist / 4, 0))
            perp = np.array([-dvec[1], dvec[0]]) / dist
            for c in (m + h * perp, m - h * perp):
                inl = np.abs(np.hypot(*(pts - c).T) - r) < 0.012
                if inl.sum() > best_n:
                    best, best_n = c, inl.sum()
    c = best
    for _ in range(5):                      # least squares on the inliers
        inl = np.abs(np.hypot(*(pts - c).T) - r) < 0.012
        q = pts[inl]
        c = c + np.mean(q - c - r * (q - c) / np.hypot(*(q - c).T)[:, None], axis=0)
    return c


def words_near(page, x0, x1, y0, y1):
    return [w for w in page.get_text("words") if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1]


def num(s):
    return float(s.replace("–", "-").replace("−", "-"))


# ---------------------------------------------------------------- Figure 3 (page 13)
def volcano(doc):
    page = doc[12]
    ds = paths(page)
    xt, yt = [], []                          # (pt position, label)
    for d in ds:
        r, ops = d["rect"], "".join(i[0] for i in d["items"])
        if d["type"] == "f" and ops == "re":
            if abs(r.width - 0.5) < 0.05 and 2.7 < r.height < 2.95 and 570 < r.y0 < 580 and 230 < r.x0 < 390:
                xt.append((r.x0 + r.width / 2, r.y0))
            if abs(r.height - 0.5) < 0.05 and 2.7 < r.width < 2.95 and 200 < r.x0 < 215 and 380 < r.y0 < 570:
                yt.append((r.y0 + r.height / 2, r.x0))
    xcal, ycal = [], []
    for x, y in xt:
        w = words_near(page, x - 8, x + 8, y + 2, y + 16)
        w = [v for v in w if re.fullmatch(r"[–-]?\d+", v[4])]
        xcal.append((x, num(w[0][4])))
    for y, x in yt:
        w = words_near(page, x - 22, x, y - 5, y + 5)
        w = [v for v in w if re.fullmatch(r"\d+", v[4])]
        ycal.append((y, num(w[0][4])))
    bx, ax = np.polyfit(*zip(*xcal), 1)       # value = ax + bx * pt   (np.polyfit returns slope first)
    by, ay = np.polyfit(*zip(*ycal), 1)
    print(f"Figure 3: x ticks {sorted(v for _, v in xcal)}, y ticks {sorted(v for _, v in ycal)}; "
          f"largest tick residual x {max(abs(ax + bx * p - v) for p, v in xcal):.5f}, "
          f"y {max(abs(ay + by * p - v) for p, v in ycal):.5f}")
    rows = []
    for d in ds:
        r = d["rect"]
        fill = tuple(round(float(v), 2) for v in d["fill"]) if d.get("fill") else None
        if (d["type"] == "f" and fill in VOLCANO_CLASS and 2.4 < r.width < 2.8 and 2.6 < r.height < 3.0
                and 215 < r.x0 < 420 and 360 < r.y0 < 580):
            c = outline_points(d)
            cx = (c[:, 0].min() + c[:, 0].max()) / 2
            cy = (c[:, 1].min() + c[:, 1].max()) / 2   # the path also has two short line segments: curves only
            rows.append((d["seqno"], cx, cy, VOLCANO_CLASS[fill]))
    rows.sort()
    out = []
    for k, (sq, cx, cy, cls) in enumerate(rows, 1):
        out.append({"figure": "Figure 3", "panel": "Volcano plot (stromal-1 modules)", "group": cls, "dot": k,
                    "draw_order": sq, "x_pt": f"{cx:.4f}", "y_pt": f"{cy:.4f}",
                    "x": f"{ax + bx * cx:.5f}", "y": f"{ay + by * cy:.5f}"})
    return out


# ---------------------------------------------------------------- Figure 5d (page 22)
def strip(doc):
    page = doc[21]
    ds = paths(page)
    # x axis: ticks 1, 2, 3 below the panels
    xcal = []
    for d in ds:
        r, ops = d["rect"], "".join(i[0] for i in d["items"])
        if d["type"] == "f" and ops == "lll" and abs(r.width - 0.5) < 0.05 and 2.7 < r.height < 2.95 and r.y0 > 240:
            w = [v for v in words_near(page, r.x0, r.x1, r.y1, r.y1 + 16) if re.fullmatch(r"\d", v[4])]
            if w:
                xcal.append(((r.x0 + r.x1) / 2, num(w[0][4])))
    bx, ax = np.polyfit(*zip(*xcal), 1)
    # y axes: for each panel the tick lines next to the labels 10.0, 1.0, 0.1
    ticks = []
    for d in ds:
        r, ops = d["rect"], "".join(i[0] for i in d["items"])
        if d["type"] == "f" and ops in ("re", "lll") and r.x0 < 95 < r.x1 and r.height < 0.6 and r.width < 1.6 and r.y1 < 260:
            ticks.append((r.y0 + r.y1) / 2)
    labs = sorted([w for w in page.get_text("words") if w[0] < 95 and w[1] < 255 and w[4] in ("10.0", "1.0", "0.1")],
                  key=lambda w: w[1])
    cal = np.array([(min(ticks, key=lambda t: abs(t - (w[1] + w[3]) / 2)), np.log10(float(w[4]))) for w in labs])
    cal = cal.reshape(6, 3, 2)
    panels = []                                # per panel: log10(expression) = a + b * y_pt
    for k in range(6):
        b, a = np.polyfit(cal[k, :, 0], cal[k, :, 1], 1)
        panels.append((a, b))
        print(f"Figure 5d panel {GENES[k]}: ticks at y = {np.round(cal[k, :, 0], 3).tolist()} pt, "
              f"{-1 / b:.4f} pt per decade, largest tick residual {np.abs(a + b * cal[k, :, 0] - cal[k, :, 1]).max():.5f} decades")
    # dots: base-colour circles, split into panels where the drawing order jumps (axis ticks of the next panel)
    dots = []
    for d in ds:
        r = d["rect"]
        fill = tuple(round(float(v), 2) for v in d["fill"]) if d.get("fill") else None
        if d["type"] == "f" and fill in STATE_FILL and 0.7 < r.width < 1.4 and 0.5 < r.height < 1.4 and r.y0 < 245:
            dots.append((d["seqno"], d, STATE_FILL[fill]))
    dots.sort(key=lambda t: t[0])
    panel_of, k, last = [], 0, None
    for sq, d, s in dots:
        if last is not None and sq - last > 5:
            k += 1
        panel_of.append(k)
        last = sq
    assert k == 5, f"expected 6 panels, found {k + 1}"
    out, count = [], {}
    for (sq, d, s), k in zip(dots, panel_of):
        pts = outline_points(d)
        cx, cy = centre_of_known_radius(pts, R_DOT)
        a, b = panels[k]
        count[(k, s)] = count.get((k, s), 0) + 1
        out.append({"figure": "Figure 5d", "panel": GENES[k], "group": f"State {s}", "dot": count[(k, s)],
                    "draw_order": sq, "x_pt": f"{cx:.4f}", "y_pt": f"{cy:.4f}",
                    "x": f"{ax + bx * cx:.5f}", "y": f"{10 ** (a + b * cy):.6f}"})
    print("Figure 5d dots per gene and state:", sorted(set(count.values())), f"({len(out)} dots)")
    return out


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    rows = volcano(doc) + strip(doc)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.name}: {len(rows)} dots")


if __name__ == "__main__":
    main()
