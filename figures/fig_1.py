"""Figure 1: study design (no data).

Usage: python fig_1.py <output folder>
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
})
W, H = 150, 109
INK = "#191919"
HEDEF, OGRENILEN = "#dcebf6", "#bdbdbd"
RL0, RH0 = "$R_\\mathrm{L0}$", "$R_\\mathrm{H0}$"
RL, RH, RHS = "$R_\\mathrm{L}$", "$R_\\mathrm{H}$", "$\\hat{R}_\\mathrm{H}$"

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
kutular = []


def kutu(x0, y0, x1, y1, fc="white", lw=0.8, ls="-", ec=INK, z=2):
    r = 1.4
    ax.add_patch(FancyBboxPatch((x0 + r, y0 + r), x1 - x0 - 2 * r, y1 - y0 - 2 * r,
                                boxstyle=f"round,pad={r},rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    return x0, y0, x1, y1


def yazi(k, x, y, s, **kw):
    kw = {"ha": "left", "va": "top", "linespacing": 1.22, "color": INK, "zorder": 6, **kw}
    kutular.append((k, ax.text(x, y, s, **kw)))


def orta(k, s, **kw):
    yazi(k, (k[0] + k[2]) / 2, (k[1] + k[3]) / 2, s, ha="center", va="center", **kw)


def ok(x0, y0, x1, y1, ls="-", lw=1.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=5,
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=lw, ls=ls,
                                color=INK, shrinkA=0, shrinkB=0))


UST, ALT = 108, 60


def maddeler(k, x, y, liste):
    for m in liste:
        yazi(k, x, y, "•")
        yazi(k, x + 2.6, y, m)
        y -= 3.9 + 3.3 * m.count("\n")


a = kutu(1, ALT, 43, UST)
yazi(a, 3.5, 105.5, "1  Preliminary analysis", fontweight="bold")
yazi(a, 3.5, 99, "30T set, discharge pulses\n(1C to 4C, 8C and 11.5C)")
yazi(a, 3.5, 88, "Chosen here:")
maddeler(a, 3.5, 83.5, ["form of the main rule", "calibration on\nshallow records", "band limits"])
b = kutu(51, ALT, 92, UST)
yazi(b, 53.5, 105.5, "2  Analysis plan frozen", fontweight="bold")
yazi(b, 53.5, 99, "Fixed before the\nhigh-current resistances\nto be evaluated were used:")
maddeler(b, 53.5, 84.7, ["criteria", "rules", "bands", "decision thresholds"])
c = kutu(100, ALT, 149, UST)
yazi(c, 102.5, 105.5, "3  Tests", fontweight="bold")
c1 = kutu(102, 86.2, 147, 101.4, lw=1.6)
c2 = kutu(102, 70, 147, 85)
c3 = kutu(102, 61.6, 147, 69, ls=(0, (1, 1.2)))
for kk, m in ((c1, "Primary test: Kokam set\ndifferent laboratory, six packs\n1C to 3C discharge\nleave-one-pack-out"),
              (c2, "Secondary test: 30T set\nfive ageing groups\n1C discharge to 6C charge\nleave-one-group-out"),
              (c3, "Comparison: A123 set and\nsecond 30T set")):
    yazi(kk, 104, (kk[1] + kk[3]) / 2, m, va="center")
ok(43, 84, 51, 84)
ok(92, 84, 100, 84)

s = kutu(1, 1, 149, 54, fc="#f6f6f6", z=1)
ok(124.5, ALT, 124.5, 54)
yazi(s, 3.5, 51.7, "For each held-out unit", fontweight="bold")
g1 = kutu(4, 31, 46, 42, fc=HEDEF)
orta(g1, f"fresh {RL0} and {RH0}\n(first check-up, measured once)", fontsize=8)
g2 = kutu(4, 17, 46, 28, fc=HEDEF)
orta(g2, f"aged {RL}\nat each check-up")
u = kutu(52, 41, 110, 51.5, fc=OGRENILEN)
orta(u, "exponent $\\beta$ learned from the other units\n(records with 0 < $u$ < 0.6)")
k = kutu(56, 21.5, 106, 36, lw=1.6)
yazi(k, 81, 34.3, "power-law scaling", ha="center", fontweight="bold")
yazi(k, 81, 26.2, f"{RHS} = {RH0} · ({RL} / {RL0})$^{{\\beta}}$", ha="center", va="center", fontsize=9)
t = kutu(116, 21.5, 146, 36)
orta(t, f"predicted {RHS}\nat that check-up")
h = kutu(56, 3.5, 146, 14, ls=(0, (4, 2)))
orta(h, f"aged {RH} of the held-out unit: not used in the prediction,\nonly to compute the error $e$")
ok(46, 33.5, 56, 33.5)
ok(46, 24.5, 56, 24.5)
ok(81, 41, 81, 36)
ok(106, 28.75, 116, 28.75)
ok(131, 14, 131, 21.5, ls=(0, (3, 1.5)))
yazi(s, 129.5, 17.8, "error $e$", ha="right", va="center")

fig.canvas.draw()
inv = ax.transData.inverted()
for (x0, y0, x1, y1), y in kutular:
    q = y.get_window_extent().transformed(inv)
    assert q.x0 > x0 + 0.8 and q.x1 < x1 - 0.8 and q.y0 > y0 + 0.4 and q.y1 < y1 - 0.4, (
        y.get_text(), q, (x0, y0, x1, y1))
os.makedirs(sys.argv[1], exist_ok=True)
fig.savefig(os.path.join(sys.argv[1], "Fig1.png"), dpi=600)
fig.savefig(os.path.join(sys.argv[1], "Fig1.pdf"))
