"""Figure 2: Kokam set, v against u (a) and prediction error against u (b).

Usage: python fig_2.py <results folder> <output folder>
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
S = pd.read_csv(os.path.join(B, "S_kokam.csv"))
P = pd.read_csv(os.path.join(B, "parametreler.csv"))

t1 = S[S.model == "T1-sig"].copy()
k1 = S[S.model == "K1"].copy()
assert t1.cozuldu.all() and k1.cozuldu.all()
beta = P[(P.parca == "kokam") & (P.dilim == "birincil") & (P.taban == "B1") & (P.model == "T1-sig")]
beta_q = beta.q.astype(float)
bmin, bmax = beta_q.min(), beta_q.max()

paketler = sorted(t1.birim.unique(), key=lambda s: int(s.split("_")[1]))
renk = dict(zip(paketler, O.PAKET_RENK))
isaret = dict(zip(paketler, O.PAKET_ISARET))
ad = {p: f"Pack {p.split('_')[1]}" for p in paketler}

fig, (axa, axb) = plt.subplots(2, 1, figsize=(O.GENISLIK, 172 * O.MM))
fig.subplots_adjust(left=0.095, right=0.985, bottom=0.155, top=0.93, hspace=0.42)
umax = 0.9
for ax in (axa, axb):
    ax.set_xlim(0, umax)
    O.bantlar(ax, 0, umax)

uu = np.linspace(0, umax, 50)
axa.plot(uu, uu, color=O.INK, lw=0.9, ls=(0, (5, 2)), zorder=2)
axa.fill_between(uu, bmin * uu, bmax * uu, color="#333333", alpha=0.55, lw=0, zorder=2)
axa.plot(uu, 0.5 * (bmin + bmax) * uu, color="#333333", lw=0.8, zorder=2)
for p in paketler:
    d = t1[t1.birim == p]
    axa.scatter(d.u, d.v, s=24 * O.BOY[isaret[p]], marker=isaret[p], facecolor=renk[p], edgecolor="white",
                linewidth=0.4, zorder=3, label=ad[p])
axa.set_xlabel("$u = \\ln(R_\\mathrm{L}/R_\\mathrm{L0})$")
axa.set_ylabel("$v = \\ln(R_\\mathrm{H}/R_\\mathrm{H0})$")
axa.set_ylim(-0.02, 0.96)
axa.annotate("$v = u$ (proportional scaling)", xy=(0.47, 0.47), xytext=(0.36, 0.60),
             fontsize=8, color=O.INK, ha="right", va="center",
             arrowprops=dict(arrowstyle="-", lw=0.5, color=O.INK))
axa.annotate("$v = \\beta u$ (power-law scaling)\n"
             f"$\\beta$ = {O.virgul(bmin, 2)}–{O.virgul(bmax, 2)}",
             xy=(0.74, 0.82 * 0.74), xytext=(0.70, 0.22), fontsize=8, ha="center",
             va="center", color=O.INK,
             arrowprops=dict(arrowstyle="-", lw=0.5, color=O.INK),
             bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
axa.set_title("(a)", loc="left", fontweight="bold", x=-0.095, y=1.10)

O.bes_cizgileri(axb)
for p in paketler:
    d1 = t1[t1.birim == p]
    dk = k1[k1.birim == p]
    axb.scatter(dk.u, dk.e, s=24 * O.BOY[isaret[p]], marker=isaret[p], facecolor="white", edgecolor=renk[p],
                linewidth=1.0, zorder=3)
    axb.scatter(d1.u, d1.e, s=24 * O.BOY[isaret[p]], marker=isaret[p], facecolor=renk[p], edgecolor="white",
                linewidth=0.4, zorder=4)
ylo = min(t1.e.min(), k1.e.min())
yhi = max(t1.e.max(), k1.e.max())
axb.set_ylim(min(-7.5, np.floor(ylo) - 1.5), np.ceil(yhi) + 3.5)
axb.set_yticks([-5, 0, 5, 10, 15, 20, 25])
axb.set_xlabel("$u = \\ln(R_\\mathrm{L}/R_\\mathrm{L0})$")
axb.set_ylabel("$e$, prediction error (%)")
hp = [Line2D([], [], ls="", marker=isaret[p], ms=5.5 * O.BOY[isaret[p]] ** 0.5, mfc=renk[p], mec="white", mew=0.4) for p in paketler]
fig.legend(hp, [ad[p] for p in paketler], loc="lower center", ncol=6, frameon=False,
           handletextpad=0.1, columnspacing=1.4, bbox_to_anchor=(0.54, 0.035))
h = [Line2D([], [], ls="", marker="o", ms=5.5, mfc="#555555", mec="white", mew=0.4),
     Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec="#555555", mew=1.0)]
fig.legend(h, ["power-law scaling", "proportional scaling"], loc="lower center", ncol=2, frameon=False,
           handletextpad=0.1, columnspacing=1.8, bbox_to_anchor=(0.54, 0.003), title=None)
axb.set_title("(b)", loc="left", fontweight="bold", x=-0.095, y=1.10)

for ax in (axa, axb):
    O.eksen_virgul(ax)
    O.ust_eksen_oran(ax)

O.kaydet(fig, CIKTI, "Fig2")
