import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Wedge, Polygon, Ellipse
from matplotlib.collections import LineCollection
plt.rcParams.update({'font.family': 'DejaVu Sans'})
INK = '#1F2A44'; GREY = '#8A8F99'
COL = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'red': '#D55E00', 'purple': '#CC79A7', 'sky': '#56B4E9'}

fig = plt.figure(figsize=(12, 4.1), dpi=220); fig.patch.set_facecolor('white')
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 120); ax.set_ylim(0, 41); ax.axis('off')
ax.add_patch(FancyBboxPatch((1, 1), 118, 39, boxstyle='round,pad=0,rounding_size=1.5', fc='#FAFAF8', ec='#D9DBE0', lw=1.0))

# ---- title ----

def shadow(x, y, w, h):
    ax.add_patch(Ellipse((x + w / 2, y - 0.6), w * 1.05, 2.2, fc='#000000', alpha=0.08, ec='none', zorder=1))

def network(cx, cy, s=1.0, noisy=False, col=COL['blue']):
    layers = [3, 5, 5, 3]; xs = [cx - 6 * s + i * 4 * s for i in range(4)]
    pos = []
    for i, n in enumerate(layers):
        ys = [cy + (k - (n - 1) / 2) * 2.6 * s for k in range(n)]; pos.append([(xs[i], y) for y in ys])
    rng = np.random.default_rng(3); segs = []; cols = []
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                segs.append([p, q]); cols.append(col if not noisy else (col if rng.random() < 0.55 else COL['red']))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.7 * s, alpha=0.55, zorder=2))
    for layer in pos:
        for (x, y) in layer: ax.add_patch(Circle((x, y), 0.85 * s, fc='white', ec=col, lw=1.3 * s, zorder=3))
    if noisy:
        for _ in range(26):
            x = cx + (rng.random() - 0.5) * 14 * s; y = cy + (rng.random() - 0.5) * 12 * s
            ax.add_patch(Circle((x, y), 0.32 * s, fc=COL['red'], ec='none', alpha=0.85, zorder=4))

def image_tile(x, y, w, h, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.5', fc='#DDDDDD', ec=GREY, lw=0.7, zorder=3))
    rng = np.random.default_rng(1)
    if kind == 'noisy':
        ax.scatter(x + rng.random(140) * w, y + rng.random(140) * h, s=1.6, c='#444444', zorder=4)
    elif kind == 'clean':
        ax.add_patch(Circle((x + w * 0.55, y + h * 0.55), min(w, h) * 0.3, fc='#8FB8DE', ec='none', zorder=4)); ax.add_patch(Rectangle((x, y), w, h * 0.3, fc='#A9C9A0', ec='none', zorder=4))

def crossbar(cx, cy, s=1.0, n=5, glow=COL['orange']):
    # isometric-ish grid
    dx, dy = 2.2 * s, 1.2 * s
    for i in range(n):
        x0, y0 = cx - (n - 1) * dx / 2 + i * dx, cy - (n - 1) * dy / 2
        ax.plot([x0, x0 + (n - 1) * 0.0], [y0 - 3.5 * s, y0 + (n - 1) * dy + 3.5 * s], color=INK, lw=1.0 * s, zorder=2)
    for j in range(n):
        y0 = cy - (n - 1) * dy / 2 + j * dy
        ax.plot([cx - (n - 1) * dx / 2 - 3.5 * s, cx + (n - 1) * dx / 2 + 3.5 * s], [y0, y0], color=INK, lw=1.0 * s, zorder=2)
    rng = np.random.default_rng(7)
    for i in range(n):
        for j in range(n):
            x = cx - (n - 1) * dx / 2 + i * dx; y = cy - (n - 1) * dy / 2 + j * dy; a = 0.35 + 0.65 * rng.random()
            ax.add_patch(Circle((x, y), 0.9 * s, fc=glow, ec='none', alpha=0.25, zorder=3)); ax.add_patch(Circle((x, y), 0.5 * s, fc=glow, ec='none', alpha=a, zorder=4))

def gauge(cx, cy, r, value_angle):
    ax.add_patch(Wedge((cx, cy), r, 0, 180, width=r * 0.32, fc='#E8EEF5', ec='none', zorder=2))
    ax.add_patch(Wedge((cx, cy), r, 95, 180, width=r * 0.32, fc=COL['green'], ec='none', alpha=0.85, zorder=3))
    ax.add_patch(Wedge((cx, cy), r, 55, 95, width=r * 0.32, fc=COL['orange'], ec='none', alpha=0.85, zorder=3))
    ax.add_patch(Wedge((cx, cy), r, 0, 55, width=r * 0.32, fc=COL['red'], ec='none', alpha=0.85, zorder=3))
    a = np.deg2rad(value_angle); ax.plot([cx, cx + 0.8 * r * np.cos(a)], [cy, cy + 0.8 * r * np.sin(a)], color=INK, lw=2.2, zorder=5, solid_capstyle='round')
    ax.add_patch(Circle((cx, cy), r * 0.1, fc=INK, ec='none', zorder=6))
    ax.text(cx - r * 1.05, cy - 1.6, 'R < 1', fontsize=7, color=COL['green'], ha='center', fontweight='bold')
    ax.text(cx + r * 1.05, cy - 1.6, 'R > 1', fontsize=7, color=COL['red'], ha='center', fontweight='bold')
    ax.text(cx, cy + r * 1.12, 'R = 1', fontsize=7, color=GREY, ha='center')

def chip(cx, cy, s=1.0):
    ax.add_patch(FancyBboxPatch((cx - 7 * s, cy - 5 * s), 14 * s, 10 * s, boxstyle='round,pad=0,rounding_size=0.8', fc='#2E3A59', ec='#1A2238', lw=1.2, zorder=2))
    for k in range(7):
        x = cx - 5.2 * s + k * 1.75 * s
        ax.plot([x, x], [cy + 5 * s, cy + 6.6 * s], color='#9AA3B5', lw=1.2 * s, zorder=1); ax.plot([x, x], [cy - 5 * s, cy - 6.6 * s], color='#9AA3B5', lw=1.2 * s, zorder=1)
    for k in range(5):
        y = cy - 3.4 * s + k * 1.7 * s
        ax.plot([cx - 7 * s, cx - 8.6 * s], [y, y], color='#9AA3B5', lw=1.2 * s, zorder=1); ax.plot([cx + 7 * s, cx + 8.6 * s], [y, y], color='#9AA3B5', lw=1.2 * s, zorder=1)
    crossbar(cx, cy, s=0.75, n=6, glow=COL['sky'])

# ---- four panels ----
px = [15, 45, 75, 105]; py = 24
labels = [('DIGITAL CHECKPOINT', '', COL['blue']),
          ('NOISY FORWARD PASS', 'R = L_noisy / L_triv', COL['orange']),
          ('DOSE DECISION', 'R(σ_w) = 1 or clip w_max', COL['green']),
          ('HARDWARE-AWARE TRAINING', '', COL['purple'])]

# panel 1: digital network with clean image in / out
network(px[0] - 0.5, py + 1, s=1.0)
image_tile(px[0] - 13, py - 1.5, 4.5, 4.5, 'noisy'); image_tile(px[0] + 7.6, py - 1.5, 4.5, 4.5, 'clean')


# panel 2: noisy network + gauge
network(px[1], py + 5, s=0.85, noisy=True, col=COL['orange'])
gauge(px[1], py - 7.5, 5.6, 28)

# panel 3: dose dial + two outcomes
ax.add_patch(Circle((px[2], py + 2), 6.2, fc='white', ec=INK, lw=1.4, zorder=2))
for k, ang in enumerate(np.linspace(215, -35, 9)):
    a = np.deg2rad(ang); ax.plot([px[2] + 5.2 * np.cos(a), px[2] + 6.0 * np.cos(a)], [py + 2 + 5.2 * np.sin(a), py + 2 + 6.0 * np.sin(a)], color=INK, lw=1, zorder=3)
ax.add_patch(Wedge((px[2], py + 2), 6.1, 95, 215, width=1.1, fc=COL['green'], ec='none', alpha=0.8, zorder=2))
ax.add_patch(Wedge((px[2], py + 2), 6.1, -35, 95, width=1.1, fc=COL['red'], ec='none', alpha=0.6, zorder=2))
a = np.deg2rad(140); ax.plot([px[2], px[2] + 4.3 * np.cos(a)], [py + 2, py + 2 + 4.3 * np.sin(a)], color=INK, lw=2.4, zorder=5, solid_capstyle='round'); ax.add_patch(Circle((px[2], py + 2), 0.6, fc=INK, zorder=6))
ax.text(px[2], py + 2 - 3.2, 'σ_w', fontsize=8, color=INK, ha='center', fontweight='bold')
ax.text(px[2] - 7.6, py + 8.4, 'σ_safe', fontsize=7, color=COL['green'], ha='center', fontweight='bold')
ax.text(px[2] + 7.6, py + 8.4, 'example', fontsize=7, color=COL['red'], ha='center')

# panel 4: chip + outcome images
chip(px[3], py + 3.5, s=1.0)
image_tile(px[3] - 11.5, py - 10.2, 4.2, 4.2, 'noisy'); ax.text(px[3] - 9.4, py - 11.4, 'in', fontsize=6, color=GREY, ha='center')
ax.add_patch(FancyArrowPatch((px[3] - 6.6, py - 8.1), (px[3] - 2.6, py - 8.1), arrowstyle='-|>', mutation_scale=9, color=COL['green'], lw=1.3, zorder=5))
image_tile(px[3] - 2, py - 10.2, 4.2, 4.2, 'clean'); ax.text(px[3] + 0.1, py - 11.4, 'survives (R < 1)', fontsize=6, color=COL['green'], ha='center')
image_tile(px[3] + 7.2, py - 10.2, 4.2, 4.2, 'noisy'); ax.text(px[3] + 9.3, py - 11.4, 'identity (R > 1)', fontsize=6, color=COL['red'], ha='center')
ax.plot([px[3] + 7.4, px[3] + 11.2], [py - 10, py - 6.2], color=COL['red'], lw=1.6, zorder=6); ax.plot([px[3] + 7.4, px[3] + 11.2], [py - 6.2, py - 10], color=COL['red'], lw=1.6, zorder=6)

# ---- arrows between panels ----
for i in range(3):
    x0 = (px[i] + px[i + 1]) / 2 - 0.5; c = [COL['red'], COL['green'], COL['orange']][i]
    ax.add_patch(Polygon([(x0, py + 3.2), (x0 + 2.6, py + 3.2), (x0 + 4.6, py + 1), (x0 + 2.6, py - 1.2), (x0, py - 1.2), (x0 + 2.0, py + 1)], closed=True, fc=c, ec='none', zorder=5))

# ---- labels ----
for (x, (t1, t2, c)) in zip(px, labels):
    ax.text(x, 6.0, t1, fontsize=9.2, fontweight='bold', color=c, ha='center')
    if t2: ax.text(x, 3.3, t2, fontsize=8, color=INK, ha='center')
fig.savefig('figs_nc/Fig1_overview.png', dpi=220, facecolor='white'); print('ok')
