import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.path import Path
from matplotlib.tri import Triangulation
rng = np.random.default_rng(11)
W = H = 512
CX, CY = 256, 262 

def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def lerp(a, b, t):
    return np.array(a) * (1 - t) + np.array(b) * t

HX, HY, S = 256, 282, 11.2
tt = np.linspace(0, 2 * np.pi, 500)
hx = 16 * np.sin(tt) ** 3
hy = 13 * np.cos(tt) - 5 * np.cos(2 * tt) - 2 * np.cos(3 * tt) - np.cos(4 * tt)
heart = np.c_[HX + hx * S, HY - (hy + 2.5) * S]
hpath = Path(heart)
ytop, ybot = heart[:, 1].min(), heart[:, 1].max()
bpts = heart[::14]
cand = np.c_[rng.uniform(70, 445, 1500), rng.uniform(ytop, ybot, 1500)]
cand = cand[hpath.contains_points(cand, radius=-10)]

inner = []
for p in cand:
    if all(np.hypot(*(p - q)) > 34 for q in inner):
        inner.append(p)
    if len(inner) > 70:
        break
inner = np.array(inner)
pts = np.vstack([bpts, inner, [[CX, CY]]])
tri = Triangulation(pts[:, 0], pts[:, 1])

edges = []
for a, b in tri.edges:
    mid = (pts[a] + pts[b]) / 2
    if hpath.contains_point(mid):
        edges.append((pts[a], pts[b]))
edges = np.array(edges) 
emid = edges.mean(axis=1)
edist = np.hypot(emid[:, 0] - CX, emid[:, 1] - CY)
tcol = np.clip(edist / 190, 0, 1)[:, None]
edge_rgb = np.array([1.0, 0.72, 0.30]) * (1 - tcol) + np.array([1.0, 0.18, 0.42]) * tcol
edge_start = 105 + (1 - np.clip(edist / 200, 0, 1)) * 55 + rng.uniform(0, 25, len(edges))

polys, fcols = [], []
for ia, ib, ic in tri.triangles:
    tp = pts[[ia, ib, ic]]
    c = tp.mean(axis=0)
    if hpath.contains_point(c):
        d = np.hypot(c[0] - CX, c[1] - CY)
        g = np.clip(d / 190, 0, 1)
        col = lerp([0.85, 0.15, 0.20], [0.35, 0.03, 0.18], g) * rng.uniform(0.7, 1.2)
        polys.append(tp)
        fcols.append(np.clip(col, 0, 1))
fcols = np.array(fcols)

fig = plt.figure(figsize=(5.12, 5.12), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
yy, xx = np.mgrid[0:H, 0:W]
r = np.hypot(xx - W / 2, yy - H / 2) / (W * 0.72)
bg = lerp([0.13, 0.03, 0.26], [0.015, 0.01, 0.07], np.clip(r, 0, 1)[..., None])
ax.imshow(np.clip(bg, 0, 1), extent=[0, W, H, 0], zorder=0)

def halo(cx, cy, sx, sy, rgb, strength):
    g = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    a = np.zeros((H, W, 4))
    a[..., :3] = rgb
    a[..., 3] = np.clip(g * strength, 0, 1)
    return a

heart_halo = ax.imshow(halo(HX, HY - 10, 170, 150, [1.0, 0.15, 0.35], 0.55),
                       extent=[0, W, H, 0], zorder=1, alpha=0)
core_halo = ax.imshow(halo(CX, CY, 55, 55, [1.0, 0.92, 0.85], 1.0),
                      extent=[0, W, H, 0], zorder=9, alpha=0)

rays = []
for _ in range(170):
    ang = rng.uniform(0, 2 * np.pi)
    r0 = rng.uniform(150, 230)
    r1 = r0 + rng.uniform(70, 260)
    rm = (r0 + r1) / 2
    bend = rng.choice([-1, 1]) * rng.uniform(0.04, 0.16) * (rng.random() < 0.45)
    p0 = (CX + r0 * np.cos(ang), CY + r0 * np.sin(ang))
    p1 = (CX + rm * np.cos(ang), CY + rm * np.sin(ang))
    p2 = (CX + r1 * np.cos(ang + bend), CY + r1 * np.sin(ang + bend))
    poly = np.vstack([np.linspace(p0, p1, 18), np.linspace(p1, p2, 18)])
    col = [(0.35, 0.72, 1.0), (0.55, 0.45, 1.0), (1.0, 0.35, 0.62), (0.3, 0.9, 1.0)][rng.integers(4)]
    rays.append((poly, rng.uniform(20, 75), rng.uniform(30, 55), col,
                 rng.uniform(0.5, 1.1), rng.uniform(0.35, 0.8)))
ray_lines = [ax.plot([], [], color=c, lw=lw, alpha=a, zorder=2, solid_capstyle="round")[0]
             for _, _, _, c, lw, a in rays]

NP = 260
px = rng.uniform(0, W, NP)
py = rng.uniform(0, H, NP)
pcol = np.array([(1, .45, .7), (.4, .75, 1), (1, 1, 1), (1, .3, .45), (.6, .5, 1)])[rng.integers(0, 5, NP)]
psize = rng.choice([2, 3, 5, 8, 14], NP, p=[.4, .3, .15, .1, .05])
pphase = rng.uniform(0, 6.28, NP)
pspeed = rng.uniform(0.08, 0.3, NP)
pstart = rng.uniform(20, 120, NP)
sparks = ax.scatter(px, py, s=psize, c=np.c_[pcol, np.zeros(NP)], zorder=3, linewidths=0)
big = rng.choice(NP, 9, replace=False)
stars = ax.scatter(px[big], py[big], s=90, c=[(1, 1, 1, 0)] * 9, marker=(4, 2, 0),
                   linewidths=1.0, zorder=4)

facets = PolyCollection(polys, facecolors=np.c_[fcols, np.full(len(fcols), 0.0)],
                        edgecolors="none", zorder=5)
ax.add_collection(facets)
mesh = LineCollection(edges, colors=np.c_[edge_rgb, np.zeros(len(edges))],
                      linewidths=0.8, zorder=6)
ax.add_collection(mesh)

seg = np.stack([heart[:-1], heart[1:]], axis=1)
ty = np.clip(((seg[:, :, 1].mean(axis=1)) - ytop) / (ybot - ytop), 0, 1)[:, None]
top_c, mid_c, bot_c = np.array([.45, .78, 1.0]), np.array([1.0, .28, .5]), np.array([1.0, .6, .35])
out_rgb = np.where(ty < .45, lerp(top_c, mid_c, ty / .45), lerp(mid_c, bot_c, (ty - .45) / .55))
outline_layers = []
for lw, a in ((16, .06), (9, .12), (4.5, .3), (1.8, 1.0)):
    lc = LineCollection([], linewidths=lw, zorder=7, capstyle="round")
    ax.add_collection(lc)
    outline_layers.append((lc, a))
mid_i = len(seg) // 2 

core_lines = []
for lw, a, rad in ((9, .10, 26), (5, .25, 26), (2.2, .95, 26), (1.2, .8, 16), (.8, .6, 36)):
    th = np.linspace(0, 2 * np.pi, 120)
    ln, = ax.plot(CX + rad * np.cos(th), CY + rad * np.sin(th), color=(1, .95, .9),
                  lw=lw, alpha=0, zorder=10)
    core_lines.append((ln, a, rad))
spokes = []
for k in range(16):
    a_ = k * np.pi / 8
    l0, l1 = (40, 100) if k % 2 == 0 else (40, 70)
    ln, = ax.plot([CX + l0 * np.cos(a_), CX + l1 * np.cos(a_)],
                  [CY + l0 * np.sin(a_), CY + l1 * np.sin(a_)],
                  color=(1, .85, .7), lw=.7, alpha=0, zorder=10)
    spokes.append(ln)

symbols = [("E", 180, 175), ("T", 335, 190), ("A", 305, 175), ("D", 235, 385),
           ("f", 285, 385), ("θ", 215, 330), ("∫", 345, 300), ("π", 170, 255),
           ("Σ", 300, 335), ("√", 215, 215), ("∂", 350, 245), ("λ", 190, 300)]
texts = [ax.text(x, y, s, color=(1, .8, .45), fontsize=rng.integers(11, 17),
                 family="DejaVu Serif", ha="center", va="center", alpha=0, zorder=8)
         for s, x, y in symbols]
text_start = 150 + rng.uniform(0, 45, len(symbols))

T_OUTLINE, D_OUTLINE = 45, 80
T_FACET = 150
TOTAL = 290

def update(f):
    ca = ease(f / 30)
    pulse = 1 + 0.07 * np.sin(f * 0.2)
    core_halo.set_alpha(ca * (0.75 + 0.2 * np.sin(f * 0.2)))
    for ln, a, rad in core_lines:
        th = np.linspace(0, 2 * np.pi, 120)
        ln.set_data(CX + rad * pulse * np.cos(th), CY + rad * pulse * np.sin(th))
        ln.set_alpha(a * ca)
    for i, ln in enumerate(spokes):
        ln.set_alpha(0.5 * ease((f - 5) / 40) * (0.7 + 0.3 * np.sin(f * 0.15 + i)))
    for ln, (poly, s, d, c, lw, a) in zip(ray_lines, rays):
        p = ease((f - s) / d)
        k = int(p * len(poly))
        ln.set_data(poly[:k, 0], poly[:k, 1])

    tw = 0.55 + 0.45 * np.sin(pphase + f * pspeed)
    pa = np.clip(ease((f - pstart) / 25) * tw, 0, 1)
    sparks.set_facecolor(np.c_[pcol, pa])
    stars.set_edgecolor([(1, 1, 1, float(pa[i])) for i in big])

    p = ease((f - T_OUTLINE) / D_OUTLINE)
    k = int(p * (len(seg) // 2))
    lo, hi = max(mid_i - k, 0), min(mid_i + k, len(seg))
    for lc, a in outline_layers:
        lc.set_segments(seg[lo:hi])
        lc.set_color(np.c_[out_rgb[lo:hi], np.full(hi - lo, a)])

    ea = np.clip((f - edge_start) / 14, 0, 1) * (0.85 + 0.15 * np.sin(f * 0.12 + emid[:, 0] * 0.05))
    mesh.set_color(np.c_[edge_rgb, ea])
    fa = ease((f - T_FACET) / 50)
    facets.set_facecolors(np.c_[fcols, np.full(len(fcols), 0.55 * fa)])
    heart_halo.set_alpha(fa * (0.8 + 0.2 * np.sin(f * 0.12)))

    for t, s in zip(texts, text_start):
        t.set_alpha(ease((f - s) / 25) * 0.9)
    return []

anim = FuncAnimation(fig, update, frames=TOTAL, interval=40, blit=False)

if "--save" in sys.argv:
    update(TOTAL - 1)
    fig.savefig("", dpi=200, facecolor="black")
    anim.save("", writer=PillowWriter(fps=25), dpi=70)
    print("")
else:
    plt.show()