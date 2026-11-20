"""Scan every page of the article PDF for runs of plotted dots that equal a seed-42 stream.

For each page, the small filled circles (not white) are taken in drawing order. Every window of 10
consecutive dots, in x and in y, is correlated with every 10-draw window of the first 30,000
draws of three NumPy streams (uniform doubles; normals with an odd and with an even alignment).
A correlation above 0.9995 means the dots are an affine image of those draws. Prints the pages
with a match and the windows' stream positions.

Run:  python scan_pages.py        (needs sources/10.1155--humu--5565366.pdf)
"""

from pathlib import Path

import fitz
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PDF = Path(__file__).resolve().parent / "sources" / "10.1155--humu--5565366.pdf"
N, W = 30000, 10
U = np.random.RandomState(42).random_sample(N)
rs = np.random.RandomState(42)
rs.random_sample(1)
ZODD = rs.standard_normal(N)
ZEVEN = np.random.RandomState(42).standard_normal(N)
STREAMS = {"uniform": U, "normal odd": ZODD, "normal even": ZEVEN}


def prep(s):
    w = sliding_window_view(s, W)
    c = w - w.mean(1, keepdims=True)
    return c, np.sqrt((c ** 2).sum(1))


P = {k: prep(v) for k, v in STREAMS.items()}
doc = fitz.open(str(PDF))
found = {}
n_dot_pages = 0
for pno in range(len(doc)):
    dots = []
    for d in doc[pno].get_drawings(extended=True):
        if d.get("type") in ("clip", "group") or d["type"] not in ("f", "fs"):
            continue
        r = d["rect"]
        fill = tuple(round(float(v), 2) for v in d["fill"]) if d.get("fill") else None
        if (fill not in (None, (1.0, 1.0, 1.0)) and 0.5 < r.width < 8 and 0.5 < r.height < 8
                and abs(r.width - r.height) < 0.8 and sum(1 for i in d["items"] if i[0] == "c") >= 4):
            dots.append((d["seqno"], (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    if len(dots) < W:
        continue
    n_dot_pages += 1
    dots.sort()
    for axis, k in (("x", 1), ("y", 2)):
        v = np.array([d[k] for d in dots])
        for i in range(len(v) - W + 1):
            sc = v[i:i + W] - v[i:i + W].mean()
            sn = np.sqrt((sc ** 2).sum())
            if sn < 1e-9:
                continue
            for name, (c, n) in P.items():
                cc = (c @ sc) / (n * sn)
                for h in np.where(np.abs(cc) > 0.9995)[0]:
                    found.setdefault(pno + 1, set()).add((axis, name))
print(f"{n_dot_pages} of {len(doc)} pages have at least {W} plotted dots")
for p, hits in sorted(found.items()):
    print(f"page {p}: windows of {W} dots match the seed-42 stream in {sorted(hits)}")
print(f"pages with a match: {sorted(found)}")
