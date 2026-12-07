"""Digitise the Q0(E) data points of Fig. 1 in Kalboussi et al. (APL 2024 and arXiv:2410.06805)
by colour masking the embedded raster images. Usage:
    python digitize_fig1.py <fig_apl2024.png> <fig_2410.png>
The images are extracted from the arXiv PDFs with `pdfimages -png` (not redistributed here).
Axis calibration uses the major tick marks located in the images (pixel values below).
Output: data/*.csv with columns E_MVm, Q0."""
import os, sys, numpy as np
from PIL import Image

def mask(im, kind):
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    if kind == "green":
        return (g > 90) & (r < 90) & (b < 90)
    if kind == "blue":
        return (b > 150) & (r < 90) & (g < 110)

def extract(im, kind, x0, x1, y0, y1, xcal, ycal, exclude=()):
    """xcal = (px_a, logE_a, px_b, logE_b); ycal = (py_a, Q_a, py_b, Q_b)."""
    m = mask(im, kind)[y0:y1, x0:x1]
    pts = []
    for j in range(m.shape[1]):
        rows = np.where(m[:, j])[0]
        if len(rows) == 0:
            continue
        # split the column into separate blobs (scattered points) and keep each centre
        groups = np.split(rows, np.where(np.diff(rows) > 2)[0] + 1)
        for gr in groups:
            pts.append((x0 + j, y0 + gr.mean()))
    pts = np.array(pts)
    for (ex0, ex1, ey0, ey1) in exclude:            # legend symbols
        pts = pts[~((pts[:, 0] > ex0) & (pts[:, 0] < ex1) & (pts[:, 1] > ey0) & (pts[:, 1] < ey1))]
    px, py = pts[:, 0], pts[:, 1]
    logE = xcal[1] + (px - xcal[0]) * (xcal[3] - xcal[1]) / (xcal[2] - xcal[0])
    Q = ycal[1] + (py - ycal[0]) * (ycal[3] - ycal[1]) / (ycal[2] - ycal[0])
    return 10**logE, Q

def save(name, E, Q):
    os.makedirs("data", exist_ok=True)
    o = np.argsort(E)
    np.savetxt(f"data/{name}.csv", np.c_[E[o], Q[o]], delimiter=",", header="E_MVm,Q0",
               comments="")
    print(f"data/{name}.csv: {len(E)} points, E {E.min():.1e}-{E.max():.1e} MV/m")

a = np.array(Image.open(sys.argv[1]).convert("RGB")).astype(int)
b = np.array(Image.open(sys.argv[2]).convert("RGB")).astype(int)
ya = (452, 1e10, 13, 7e10)                         # APL 2024, both panels share the y axis
pa = dict(x0=108, x1=700, y0=14, y1=450, xcal=(154, -3, 636, 1), ycal=ya)
pb = dict(x0=812, x1=1395, y0=14, y1=450, xcal=(810, -4, 1334, 1), ycal=ya)
pc = dict(x0=142, x1=700, y0=60, y1=497, xcal=(140, -3, 604, 1), ycal=(454, 2e10, 99, 1.4e11),
          exclude=[(230, 300, 255, 330)])
for nm, im, p, kinds in [("apl2024_4h", a, pa, ("green", "blue")),
                         ("apl2024_10h", a, pb, ("green", "blue")),
                         ("arxiv2410_anneal", b, pc, ("green", "blue"))]:
    for k in kinds:
        E, Q = extract(im, k, **p)
        save(f"{nm}_{'baseline' if k == 'green' else 'treated'}", E, Q)
