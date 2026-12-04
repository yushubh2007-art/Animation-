import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
rng = np.random.default_rng(7)
N = 5000
X_MAX = np.sqrt(5)
x = np.linspace(-X_MAX, X_MAX, N)
y = np.cbrt(x**2) + 0.9 * np.sqrt(np.clip(5 - x**2, 0, None)) * np.sin(10 * np.pi * x)

def wobble(arr, amp):
    noise = rng.normal(0, 1, arr.size)
    kernel = np.ones(40) / 40
    return arr + amp * np.convolve(noise, kernel, mode="same") * 6

strokes = [
    (wobble(x, 0.004), wobble(y, 0.004), 1.6, 0.55),
    (wobble(x, 0.007), wobble(y, 0.007), 1.0, 0.35),
    (wobble(x, 0.010), wobble(y, 0.010), 0.7, 0.25),
]

PAPER = "#f3efe4"
PENCIL = "#b8283c" 
fig, ax = plt.subplots(figsize=(6, 7.5))
fig.patch.set_facecolor(PAPER)
ax.set_facecolor(PAPER)
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-2.3, 3.2)
ax.set_aspect("equal")
ax.axis("off")

lines = [ax.plot([], [], color=PENCIL, lw=lw, alpha=a,
                 solid_capstyle="round")[0] for _, _, lw, a in strokes]
tip, = ax.plot([], [], marker="o", ms=4, color="#444", alpha=0.8)

FRAMES = 220 
HOLD = 25 

def update(f):
    k = int(N * min(f, FRAMES) / FRAMES)
    k = max(k, 2)
    for ln, (sx, sy, _, _) in zip(lines, strokes):
        ln.set_data(sx[:k], sy[:k])
    tip.set_data([x[k - 1]], [y[k - 1]])
    if f >= FRAMES:
        tip.set_data([], [])
    return (*lines, tip)

anim = FuncAnimation(fig, update, frames=FRAMES + HOLD, interval=40, blit=True)

if "--save" in sys.argv:
    anim.save("pencil_heart.gif", writer=PillowWriter(fps=25), dpi=70,
              savefig_kwargs={"facecolor": PAPER})
    print("")
else:
    plt.show()