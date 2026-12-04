import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import PolyCollection
from matplotlib.path import Path
from matplotlib.tri import Triangulation
rng = np.random.default_rng(3)
W, H = 384, 672
CX, CY = 192, 325 
GOLD = "#f0a35a"
GLOW = "#ffb870"

def wobble(p0, p1, n=60, amp=0.9):
    t = np.linspace(0, 1, n)[:, None]
    pts = (1 - t) * np.array(p0, float) + t * np.array(p1, float)
    noise = rng.normal(0, 1, (n, 2))
    noise = np.apply_along_axis(lambda c: np.convolve(c, np.ones(9) / 9, "same"), 0, noise)
    return pts + noise * amp * 2.2

def polar(r, deg):
    a = np.radians(deg)
    return (CX + r * np.cos(a), CY + r * np.sin(a))

segments = [] 

def add(p0, p1, start, dur, lw=1.1, alpha=0.9):
    segments.append((wobble(p0, p1), start, dur, lw, alpha))

add((CX, CY), (CX, 30), 0, 55, 1.2)
add((CX, CY), (CX, 625), 0, 55, 1.2)
add((CX, CY), (22, CY), 5, 45, 1.0)
add((CX, CY), (362, CY), 5, 45, 1.0)

R = 165
P = [polar(R, 45 * k) for k in range(8)]
r2 = 105
Q = [polar(r2, 45 * k + 22.5) for k in range(8)]
t = 55
for k in range(8):
    add(P[k], P[(k + 3) % 8], t + k * 6, 22)
for k in range(8):
    add(P[k], P[(k + 2) % 8], t + 50 + k * 4, 20, 0.9, 0.8)
for k in range(8):
    add(Q[k], Q[(k + 3) % 8], t + 95 + k * 4, 18, 0.8, 0.7)

top, bot = (CX, 165), (CX, 498)
for pt, dy in ((top, 95), (bot, -95)):
    add(pt, (CX - 80, pt[1] + dy), 175, 18)
    add(pt, (CX + 80, pt[1] + dy), 178, 18)
add((CX - 80, 260), (CX + 80, 260), 185, 20, 0.8, 0.7)
add((CX - 80, 390), (CX + 80, 390), 188, 20, 0.8, 0.7)

for k in range(32):
    deg = 11.25 * k
    r_in = R + 18 + rng.uniform(0, 14)
    r_out = r_in + rng.uniform(10, 26)
    add(polar(r_in, deg), polar(r_out, deg), 150 + (k * 3) % 60, 12, 0.7, 0.55)

GEOM_END = 215

HX, HY = 192, 345
S = 5.4
tt = np.linspace(0, 2 * np.pi, 400)
hx = 16 * np.sin(tt) ** 3
hy = 13 * np.cos(tt) - 5 * np.cos(2 * tt) - 2 * np.cos(3 * tt) - np.cos(4 * tt)
heart = np.c_[HX + hx * S, HY - (hy + 2.5) * S]
heart_path = Path(heart)
bpts = heart[::10]
cand = np.c_[rng.uniform(100, 285, 900), rng.uniform(255, 430, 900)]
inside = cand[heart_path.contains_points(cand, radius=-6)]
inner = inside[:34]
pts = np.vstack([bpts, inner, [[HX, HY + 78]]])
tri = Triangulation(pts[:, 0], pts[:, 1])
polys, cols = [], []
for ia, ib, ic in tri.triangles:
    tri_pts = pts[[ia, ib, ic]]
    c = tri_pts.mean(axis=0)
    if not heart_path.contains_point(c):
        continue
    g = np.clip((c[1] - 262) / 165, 0, 1) 
    base = np.array([0.93, 0.18, 0.36]) * (1 - g) + np.array([0.32, 0.07, 0.30]) * g
    base = np.clip(base * rng.uniform(0.82, 1.15), 0, 1)
    polys.append(tri_pts)
    cols.append((*base, 1))

fig = plt.figure(figsize=(W / 80, H / 80), dpi=80)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

yy, xx = np.mgrid[0:H, 0:W]
bg = np.zeros((H, W, 3))
bg[...] = np.array([0.03, 0.05, 0.14])
beam = np.exp(-((xx - CX) / 75.0) ** 2) * np.clip(1 - yy / 330, 0, 1) ** 1.3
bg += beam[..., None] * np.array([0.10, 0.28, 0.50])
ax.imshow(np.clip(bg, 0, 1), extent=[0, W, H, 0], zorder=0)

halo = np.exp(-(((xx - HX) / 120.0) ** 2 + ((yy - HY) / 110.0) ** 2))
halo_rgba = np.zeros((H, W, 4))
halo_rgba[..., 0], halo_rgba[..., 1], halo_rgba[..., 2] = 0.9, 0.3, 0.6
halo_rgba[..., 3] = halo * 0.45
halo_im = ax.imshow(halo_rgba, extent=[0, W, H, 0], zorder=1, alpha=0)

seg_main, seg_glow = [], []
for pts_, s, d, lw, a in segments:
    g, = ax.plot([], [], color=GLOW, lw=lw * 3.2, alpha=0.10, zorder=2, solid_capstyle="round")
    m, = ax.plot([], [], color=GOLD, lw=lw, alpha=a, zorder=3, solid_capstyle="round")
    seg_glow.append(g)
    seg_main.append(m)

nodes = np.array(P + [top, bot, (CX, 30), (CX, 625), (22, CY), (362, CY)])
node_glow = ax.scatter(nodes[:, 0], nodes[:, 1], s=90, color=GLOW, alpha=0, zorder=4)
node_core = ax.scatter(nodes[:, 0], nodes[:, 1], s=12, color="#fff2d6", alpha=0, zorder=5)

facets = PolyCollection(polys, facecolors=cols, edgecolors=(1, 1, 1, 0.10),
                        linewidths=0.4, zorder=6, alpha=0)
ax.add_collection(facets)
h_glow = [ax.plot([], [], color="#ff9ab8", lw=w, alpha=a, zorder=7, solid_capstyle="round")[0]
          for w, a in ((14, 0.07), (9, 0.12), (5, 0.25))]
h_line, = ax.plot([], [], color="#fff0ea", lw=2.2, zorder=8, solid_capstyle="round")
tip, = ax.plot([], [], "o", ms=4, color="#ffffff", alpha=0.9, zorder=9)

HEART_START, HEART_DUR = GEOM_END, 60
FACET_START, FACET_DUR = HEART_START + HEART_DUR, 40
NODE_START = GEOM_END - 10
TOTAL = FACET_START + FACET_DUR + 40

def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def update(f):
    tipxy = None
    for (pts_, s, d, lw, a), m, g in zip(segments, seg_main, seg_glow):
        p = np.clip((f - s) / d, 0, 1)
        k = int(p * len(pts_))
        m.set_data(pts_[:k, 0], pts_[:k, 1])
        g.set_data(pts_[:k, 0], pts_[:k, 1])
        if 0 < p < 1:
            tipxy = pts_[k - 1]

    p = np.clip((f - HEART_START) / HEART_DUR, 0, 1)
    k = int(p * len(heart))
    for gl in h_glow:
        gl.set_data(heart[:k, 0], heart[:k, 1])
    h_line.set_data(heart[:k, 0], heart[:k, 1])
    if 0 < p < 1:
        tipxy = heart[k - 1]

    tip.set_data([tipxy[0]], [tipxy[1]]) if tipxy is not None else tip.set_data([], [])

    fa = ease((f - FACET_START) / FACET_DUR)
    facets.set_alpha(fa)
    halo_im.set_alpha(fa)
    na = ease((f - NODE_START) / 40)
    node_glow.set_alpha(0.25 * na)
    node_core.set_alpha(na)
    return []

anim = FuncAnimation(fig, update, frames=TOTAL, interval=40, blit=False)

if "--save" in sys.argv:
    anim.save("sacred heart", writer=PillowWriter(fps=25), dpi=60)
    print("")
else:
    plt.show()