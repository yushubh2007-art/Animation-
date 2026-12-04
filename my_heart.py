import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import hsv_to_rgb
from matplotlib.path import Path
rng = np.random.default_rng(5)

def heart_curve(n):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return (x + 1j * (y + 2.5)) / 17.0 

N = 512
z = heart_curve(N)

coef = np.fft.fft(z) / N
freq = np.fft.fftfreq(N, 1.0 / N)
order = np.argsort(-np.abs(coef))
M = 80 
ks, cs = freq[order][:M], coef[order][:M]

J = 900
taus = np.linspace(0, 1, J)
path = (cs[None, :] * np.exp(2j * np.pi * ks[None, :] * taus[:, None])).sum(axis=1)
path_xy = np.c_[path.real, path.imag]
trail_seg = np.stack([path_xy[:-1], path_xy[1:]], axis=1)
trail_hue = 0.98 - 0.45 * np.linspace(0, 1, J - 1)
trail_rgb = hsv_to_rgb(np.c_[trail_hue, np.full(J - 1, .70), np.ones(J - 1)])

LIM = 1.32
fig = plt.figure(figsize=(5, 5), dpi=80)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(-LIM, LIM)
ax.set_ylim(-LIM, LIM)
ax.set_aspect("equal")
ax.axis("off")

G = 500
yy, xx = np.mgrid[-LIM:LIM:G * 1j, -LIM:LIM:G * 1j]
rr = np.hypot(xx, yy) / (LIM * 1.2)
bg = np.array([.035, .0, .09]) * (1 - np.clip(rr, 0, 1))[..., None] ** 0 \
     + np.array([.10, .02, .16]) * np.exp(-rr ** 2 * 3)[..., None] * 0.9
ax.imshow(np.clip(bg, 0, 1), extent=[-LIM, LIM, -LIM, LIM], origin="lower", zorder=0)

core = np.exp(-((xx / .55) ** 2 + ((yy + .02) / .5) ** 2))
core_rgba = np.zeros((G, G, 4))
core_rgba[..., :3] = [1.0, .22, .55]
core_rgba[..., 3] = core * .55
core_im = ax.imshow(core_rgba, extent=[-LIM, LIM, -LIM, LIM], origin="lower",
                    zorder=1, alpha=0)

ns = 160
sx, sy = rng.uniform(-LIM, LIM, ns), rng.uniform(-LIM, LIM, ns)
sph, ssp = rng.uniform(0, 6.28, ns), rng.uniform(.05, .2, ns)
stars = ax.scatter(sx, sy, s=rng.choice([1, 2, 4], ns), c=np.zeros((ns, 4)), zorder=1, linewidths=0)
circ_lc = LineCollection([], colors=(1, 1, 1, .22), linewidths=.6, zorder=3)
ax.add_collection(circ_lc)
arm_line, = ax.plot([], [], color=(1, 1, 1), lw=.9, alpha=.6, zorder=4)
th = np.linspace(0, 2 * np.pi, 48)
cth, sth = np.cos(th), np.sin(th)

trail_layers = []
for lw, a in ((11, .06), (6, .12), (3, .35), (1.4, 1.0)):
    lc = LineCollection([], linewidths=lw, zorder=5, capstyle="round")
    ax.add_collection(lc)
    trail_layers.append((lc, a))
pen_glow = ax.scatter([], [], s=260, c=[(1, .8, .9, .25)], zorder=6)
pen = ax.scatter([], [], s=22, c=[(1, 1, 1, 1)], zorder=7)

hc = heart_curve(400)
hc = np.append(hc, hc[0])
HX_, HY_ = hc.real, hc.imag
NL = 22
scales = 0.05 + 0.95 * (np.arange(NL) / (NL - 1)) ** 1.1
layers = []
for i in range(NL):
    g, = ax.plot([], [], lw=7 - 4 * i / NL, zorder=8, solid_capstyle="round")
    l, = ax.plot([], [], lw=1.5, zorder=9, solid_capstyle="round")
    layers.append((g, l))

mv = np.c_[hc.real, hc.imag]
codes = np.full(len(mv), Path.LINETO)
codes[0], codes[-1] = Path.MOVETO, Path.CLOSEPOLY
marker = Path(mv, codes)

NP = 150
pu = rng.integers(0, 400, NP)
p0 = np.c_[hc.real[pu], hc.imag[pu]] * rng.uniform(.5, .95, NP)[:, None]
pdir = p0 / (np.linalg.norm(p0, axis=1, keepdims=True) + 1e-6)
pdir += np.array([0, .35])
pspd = rng.uniform(.004, .011, NP)
plife = rng.uniform(90, 160, NP)
poff = rng.uniform(0, 160, NP)
pph = rng.uniform(0, 6.28, NP)
psz = rng.uniform(30, 190, NP)
phue = rng.choice([.93, .97, .82, .58, .5], NP, p=[.3, .3, .2, .1, .1])
parts = ax.scatter(np.zeros(NP), np.zeros(NP), s=psz, marker=marker,
                   c=np.zeros((NP, 4)), zorder=10, linewidths=0)

signature = ax.text(0, -1.2, "", color=(1, .75, .88),
                    ha="center", va="center", fontsize=9, alpha=0, zorder=11,
                    family="DejaVu Sans")

TRACE = 210
FADE = 30
ACT2 = TRACE - 5
TOTAL = 400

def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def beat(f):
    p = (f % 52) / 52.0
    return 1 + .075 * np.exp(-((p - .10) / .045) ** 2) + .040 * np.exp(-((p - .30) / .06) ** 2)

def update(f):
    sa = (0.25 + 0.5 * (0.5 + 0.5 * np.sin(sph + f * ssp))) * ease(f / 20)
    stars.set_facecolor(np.c_[hsv_to_rgb(np.c_[np.full(ns, .75), np.full(ns, .25), np.ones(ns)]), sa])
    prog = np.clip(f / TRACE, 0, 1)
    tau = prog
    centers = np.concatenate([[0], np.cumsum(cs * np.exp(2j * np.pi * ks * tau))])
    pen_pos = centers[-1]
    circ_alpha = 1 - ease((f - TRACE) / FADE)
    if circ_alpha > 0.01:
        K = 45
        c0 = centers[:K]
        r = np.abs(cs[:K])
        segs = np.stack([c0.real[:, None] + r[:, None] * cth[None, :],
                         c0.imag[:, None] + r[:, None] * sth[None, :]], axis=2)
        circ_lc.set_segments(list(segs))
        circ_lc.set_color((1, 1, 1, .22 * circ_alpha))
        arm_line.set_data(centers.real, centers.imag)
        arm_line.set_alpha(.6 * circ_alpha)
    else:
        circ_lc.set_segments([])
        arm_line.set_data([], [])

    k = max(int(prog * (J - 1)), 1)
    t_alpha = 1.0 if f < ACT2 + 40 else 0.55
    for lc, a in trail_layers:
        lc.set_segments(trail_seg[:k])
        lc.set_color(np.c_[trail_rgb[:k], np.full(k, a * t_alpha)])
    if f < TRACE + 5:
        pen.set_offsets([[pen_pos.real, pen_pos.imag]])
        pen_glow.set_offsets([[pen_pos.real, pen_pos.imag]])
        pen.set_alpha(1)
        pen_glow.set_alpha(.25)
    else:
        pen.set_alpha(0)
        pen_glow.set_alpha(0)

    for i, (g, l) in enumerate(layers):
        start = ACT2 + (NL - 1 - i) * 3
        a = ease((f - start) / 18)
        if a <= 0:
            g.set_data([], [])
            l.set_data([], [])
            continue
        b = beat(f - i * 1.6) if f > ACT2 + 70 else 1.0
        s = scales[i] * b
        hue = .55 + .43 * (.5 + .5 * np.sin(2 * np.pi * i / NL * 1.0 - f * .045))
        rgb = hsv_to_rgb([hue, .72, 1.0])
        g.set_data(HX_ * s, HY_ * s)
        l.set_data(HX_ * s, HY_ * s)
        g.set_color((*rgb, .10 * a))
        l.set_color((*hsv_to_rgb([hue, .45, 1.0]), .95 * a))

    core_im.set_alpha(ease((f - ACT2 - 20) / 40) * (0.65 + 0.35 * (beat(f) - 1) / .075 * .5 + .0))
    age = (f + poff) % plife
    pos = p0 + pdir * (pspd * age)[:, None] * 60 * 0.12
    pos[:, 0] += .03 * np.sin(age * .09 + pph)
    life_a = np.sin(np.pi * age / plife) ** .8
    ramp = ease((f - ACT2 - 30) / 40)
    rgb = hsv_to_rgb(np.c_[phue, np.full(NP, .6), np.ones(NP)])
    parts.set_offsets(pos)
    parts.set_facecolor(np.c_[rgb, life_a * ramp * .9])
    signature.set_alpha(ease((f - 300) / 40) * .85)
    return []

anim = FuncAnimation(fig, update, frames=TOTAL, interval=40, blit=False)

if "--save" in sys.argv:
    update(TOTAL - 1 - 13)
    fig.savefig("", dpi=200, facecolor="black")
    anim.save("", writer=PillowWriter(fps=25), dpi=80)
    print("")
else:
    plt.show()