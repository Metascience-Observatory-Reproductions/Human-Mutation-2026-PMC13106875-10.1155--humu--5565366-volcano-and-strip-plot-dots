"""Overlay the generated values on Figure 3 (volcano plot) and Figure 5d (strip plot) of the article PDF.

For each figure: left, the figure as published; right, the same crop with
  - a red ring around every dot that replay.py reproduces,
  - a black + at the generated value, at the dot's own position on the other axis,
  - a grey ring around every extracted dot that is not reproduced (Figure 3, dots 1-7),
  - a label on each reproduced group with its constants.

Writes overlays/figure_3_overlay.png and overlays/figure_5_overlay.png (Figure 5d is a panel of
Figure 5). Needs PyMuPDF, NumPy and matplotlib. Run extract_figure_points.py and replay.py first.
"""

import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1155--humu--5565366.pdf"
POINTS = HERE / "Human-Mutation-2026-PMC13106875-10.1155--humu--5565366-volcano-and-strip-plot-dots.csv"
OUT = HERE / "overlays"
ZOOM = 6  # render scale, pixels per pt
RED = "#d62728"
MEANS = {"ACAP3": [3.5, 5, 2], "C1orf159": [2, 4.5, 1.5], "CCNL2": [2.5, 4, 2],
         "HES4": [0.5, 3.5, 1], "LINC01409": [1.5, 3, 1], "UBE2J2": [1, 3.5, 0.8]}


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def draw(doc, page_no, clip, rows, title_left, title_right, labels, name, note, key_of):
    """rows: dicts with x_pt, y_pt, gx_pt, gy_pt (None when not reproduced)."""
    page = doc[page_no - 1]
    img = render(page, clip)
    w_in = 7.5 * clip.width / max(clip.width, clip.height) + 0.4
    h_in = 7.5 * clip.height / max(clip.width, clip.height) + 1.0
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=110)
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title(title_left, fontsize=11)
    axes[1].set_title(title_right, fontsize=10)
    rep = [r for r in rows if r["gx_pt"] is not None]
    non = [r for r in rows if r["gx_pt"] is None]
    ax = axes[1]
    ax.scatter([r["x_pt"] for r in non], [r["y_pt"] for r in non], s=60 * ZOOM / 6, facecolors="none",
               edgecolors="0.45", linewidths=1.0)
    ax.scatter([r["x_pt"] for r in rep], [r["y_pt"] for r in rep], s=(48 if name.startswith("figure_3") else 22),
               facecolors="none", edgecolors=RED, linewidths=0.8)
    ax.scatter([r["gx_pt"] for r in rep], [r["gy_pt"] for r in rep], s=(22 if name.startswith("figure_3") else 9),
               marker="+", color="black", linewidths=0.6)
    for (x, y, text, ha, va) in labels:
        ax.annotate(text, (x, y), ha=ha, va=va, fontsize=6.5, color=RED,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.5, alpha=0.92))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.45", label="published dot, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.text(0.5, 0.07, note, ha="center", fontsize=8, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.1, wspace=0.03)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def lin(a, b):
    """Return f with f(value) = pt, fitted on pairs (value, pt)."""
    s, i = np.polyfit(a, b, 1)
    return lambda v: i + s * np.asarray(v, float)


def main():
    pts = list(csv.DictReader(open(POINTS, encoding="utf-8")))
    cmp_ = {(r["figure"], r["panel"], r["group"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    doc = fitz.open(str(PDF))

    # ---------------- Figure 3
    f3 = [r for r in pts if r["figure"] == "Figure 3"]
    fx = lin([float(r["x"]) for r in f3], [float(r["x_pt"]) for r in f3])
    fy = lin([float(r["y"]) for r in f3], [float(r["y_pt"]) for r in f3])
    rows, diffs = [], []
    for r in f3:
        c = cmp_.get((r["figure"], r["panel"], r["group"], r["dot"]))
        d = {"x_pt": float(r["x_pt"]), "y_pt": float(r["y_pt"]), "gx_pt": None, "gy_pt": None}
        if c:
            d["gx_pt"], d["gy_pt"] = float(fx(float(c["x_generated"]))), float(fy(float(c["y_generated"])))
            diffs.append(max(abs(d["gx_pt"] - d["x_pt"]), abs(d["gy_pt"] - d["y_pt"])))
        rows.append(d)
    n = sum(r["gx_pt"] is not None for r in rows)
    clip = fitz.Rect(150, 335, 540, 626)
    labels = [(442, 470, "dots 8-58\nx: draws 7-57, -12 + 24 u\ny: draws 65-115, 170 u\n(u: seed 42 uniform stream)", "left", "center")]
    draw(doc, 13, clip, rows, "Figure 3 as published (volcano plot)",
         f"Figure 3: {n} of {len(rows)} dots reproduced by NumPy seed 42, uniform()", labels, "figure_3_overlay",
         f"largest distance between a dot and its generated position: {max(diffs):.4f} pt of the PDF page", None)

    # ---------------- Figure 5d
    f5 = [r for r in pts if r["figure"] == "Figure 5d"]
    fx5 = lin([float(r["x"]) for r in f5], [float(r["x_pt"]) for r in f5])
    fy5 = {}
    for g in MEANS:
        gr = [r for r in f5 if r["panel"] == g]
        fy5[g] = lin(np.log10([float(r["y"]) for r in gr]), [float(r["y_pt"]) for r in gr])
    rows, diffs = [], []
    for r in f5:
        c = cmp_.get((r["figure"], r["panel"], r["group"], r["dot"]))
        d = {"x_pt": float(r["x_pt"]), "y_pt": float(r["y_pt"]), "gx_pt": None, "gy_pt": None}
        if c and c["x_generated"] != "":
            d["gx_pt"] = float(fx5(float(c["x_generated"])))
            d["gy_pt"] = float(fy5[r["panel"]](np.log10(float(c["y_generated"]))))
            diffs.append(max(abs(d["gx_pt"] - d["x_pt"]), abs(d["gy_pt"] - d["y_pt"])))
        rows.append(d)
    n = sum(r["gx_pt"] is not None for r in rows)
    clip = fitz.Rect(70, 25, 520, 340)
    labels = []
    for k, g in enumerate(MEANS):
        top = np.mean([float(r["y_pt"]) for r in f5 if r["panel"] == g]) - 17
        labels.append((clip.x1 - 4, top, f"{g}: m = {', '.join(f'{m:g}' for m in MEANS[g])}", "right", "center"))
    labels[0] = (clip.x1 - 4, labels[0][1], labels[0][2], "right", "center")
    draw(doc, 22, clip, rows, "Figure 5d as published (strip plot)",
         f"Figure 5d: {n} of {len(rows)} dots reproduced by NumPy seed 42, lognormal(ln m, 0.6) + uniform jitter", labels,
         "figure_5_overlay",
         f"each state: 40 draws of exp(ln m + 0.6 z) (y) and state + uniform(-0.18, 0.18) (x), m per state as listed; "
         f"largest distance {max(diffs):.4f} pt", None)
    # close-up of one group: State 1 of ACAP3
    sel = [(r, d) for r, d in zip(f5, rows) if r["panel"] == "ACAP3" and r["group"] == "State 1"]
    xs = [d["x_pt"] for _, d in sel]
    ys = [d["y_pt"] for _, d in sel]
    zc = fitz.Rect(min(xs) - 6, min(ys) - 6, max(xs) + 6, max(ys) + 6)
    pix = doc[21].get_pixmap(matrix=fitz.Matrix(24, 24), clip=zc)
    zimg = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    fz, axz = plt.subplots(figsize=(8, 8 * zc.height / zc.width + 0.7), dpi=110)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter(xs, ys, s=110, facecolors="none", edgecolors=RED, linewidths=0.9)
    axz.scatter([d["gx_pt"] for _, d in sel], [d["gy_pt"] for _, d in sel], s=60, marker="+", color="black", linewidths=0.9)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title("Figure 5d, ACAP3, State 1 (close-up): red ring = published dot, black + = generated value\n"
                  "y = exp(ln 3.5 + 0.6 z), x = 1 + uniform(-0.18, 0.18)", fontsize=9)
    fz.tight_layout()
    fz.savefig(OUT / "figure_5_zoom_acap3_state1.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
