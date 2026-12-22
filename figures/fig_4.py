"""Figure 4: 30T set, v against u (a) and prediction error in check-up order (b).

Usage: python fig_4.py <results folder> <output folder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as O
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

B, CIKTI = sys.argv[1], sys.argv[2]
S = pd.read_csv(os.path.join(B, "S_otuzt.csv"))
P = pd.read_csv(os.path.join(B, "parametreler.csv"))
t1 = S[S.model == "T1-sig"].copy().sort_values(["hucre", "kontrol_sira"])
assert t1.cozuldu.all()
beta = P[(P.parca == "otuzt") & (P.dilim == "birincil") & (P.taban == "B1")
         & (P.model == "T1-sig")].q.astype(float)
bmin, bmax = beta.min(), beta.max()

hucreler = ["BCNP", "BCNP1s", "BCR", "BOOST", "CC", "CC2"]
assert set(t1.hucre) == set(hucreler)
umin_v = min(-0.06, t1.u.min() - 0.03)
umax = max(2.62, t1.u.max() + 0.25)

fig, (axa, axb) = plt.subplots(2, 1, figsize=(O.GENISLIK, 172 * O.MM), sharex=True)
fig.subplots_adjust(left=0.095, right=0.985, bottom=0.165, top=0.925, hspace=0.14)
for ax in (axa, axb):
    ax.set_xlim(umin_v, umax)
    O.bantlar(ax, umin_v, umax)


def hucre_stil(h):
    g = "CC" if h == "CC2" else h
    return g, O.GRUP_RENK[g], O.GRUP_ISARET[g], (h != "CC2")


uu = np.linspace(0, umax, 50)
axa.plot(uu, uu, color=O.INK, lw=0.9, ls=(0, (5, 2)), zorder=2)
axa.fill_between(uu, bmin * uu, bmax * uu, color="#333333", alpha=0.55, lw=0, zorder=2)
axa.plot(uu, 0.5 * (bmin + bmax) * uu, color="#333333", lw=0.8, zorder=2)
for h in hucreler:
    g, renk, isaret, dolu = hucre_stil(h)
    d = t1[t1.hucre == h]
    axa.scatter(d.u, d.v, s=27 * O.BOY[isaret], marker=isaret, facecolor=renk if dolu else "white",
                edgecolor="white" if dolu else renk, linewidth=0.4 if dolu else 1.1, zorder=3)
axa.set_ylabel("$v = \\ln(R_\\mathrm{H}/R_\\mathrm{H0})$")
axa.set_ylim(-0.08, 2.0)
axa.annotate("$v = u$ (proportional scaling)", xy=(1.45, 1.45), xytext=(1.12, 1.66), fontsize=8,
             ha="right", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=O.INK))
axa.annotate("$v = \\beta u$ (power-law scaling)\n"
             f"$\\beta$ = {O.virgul(bmin, 2)}–{O.virgul(bmax, 2)}",
             xy=(1.6, 0.778 * 1.6), xytext=(1.85, 0.40), fontsize=8, ha="center",
             va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=O.INK),
             bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
axa.set_title("(a)", loc="left", fontweight="bold", x=-0.095, y=1.05)

O.bes_cizgileri(axb)
son = {}
for h in hucreler:
    g, renk, isaret, dolu = hucre_stil(h)
    d = t1[t1.hucre == h].sort_values("kontrol_sira")
    axb.plot(d.u, d.e, color=renk, lw=1.1, ls=O.GRUP_CIZGI[h], zorder=3)
    axb.scatter(d.u, d.e, s=27 * O.BOY[isaret], marker=isaret, facecolor=renk if dolu else "white",
                edgecolor="white" if dolu else renk, linewidth=0.4 if dolu else 1.1, zorder=4)
    son[h] = (d.u.iloc[-1], d.e.iloc[-1])
kay = {"BCNP": (0.04, -1.4), "BCR": (0.04, -3.9), "CC": (0.04, 0), "CC2": (0.05, 0)}
for h, (u, e) in son.items():
    if h in kay:
        dx, dy = kay[h]
        axb.text(u + dx, e + dy, h, fontsize=8, va="center", ha="left", color=O.INK, zorder=6)
for h, ey in (("BCNP1s", None), ("BOOST", -7.5)):
    u, e = son[h]
    axb.annotate(h, xy=(u + 0.015, e), xytext=(2.34, e if ey is None else son["BCNP1s"][1] + ey),
                 fontsize=8, va="center", ha="left", color=O.INK, zorder=6,
                 arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555",
                                 shrinkA=0.5, shrinkB=1.5))
axb.set_ylim(min(-8, np.floor(t1.e.min()) - 3), np.ceil(t1.e.max()) + 6)
axb.set_yticks([0, 20, 40, 60])
axb.set_xlabel("$u = \\ln(R_\\mathrm{L}/R_\\mathrm{L0})$")
axb.set_ylabel("$e$, error of power-law scaling (%)")
axb.set_title("(b)", loc="left", fontweight="bold", x=-0.095, y=1.02)

h = []
lab = []
for g in O.GRUP_SIRA:
    h.append(Line2D([], [], ls=O.GRUP_CIZGI[g], lw=1.1, color=O.GRUP_RENK[g], marker=O.GRUP_ISARET[g],
                    ms=5.5 * O.BOY[O.GRUP_ISARET[g]] ** 0.5, mfc=O.GRUP_RENK[g], mec="white", mew=0.4))
    lab.append(g + (" (cell CC)" if g == "CC" else ""))
h.append(Line2D([], [], ls=O.GRUP_CIZGI["CC2"], lw=1.1, marker="v", ms=5.5 * O.BOY["v"] ** 0.5, mfc="white",
                mec=O.GRUP_RENK["CC"], color=O.GRUP_RENK["CC"], mew=1.1))
lab.append("CC2 (second cell of group CC)")
fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.54, 0.0), frameon=False, ncol=3,
           title="Ageing group", handletextpad=0.5, handlelength=3.6, columnspacing=1.6,
           alignment="left")

for ax in (axa, axb):
    O.eksen_virgul(ax)
O.ust_eksen_oran(axa, ekstra=(3.0, 5.0, 10.0))
O.kaydet(fig, CIKTI, "Fig4")
