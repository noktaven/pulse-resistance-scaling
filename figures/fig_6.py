"""Figure 6 (ana) and figure S1 (ek): sustained exceedance in the 30T and second 30T sets.

Usage: python fig_6.py <results folder> <output folder> <ana|ek>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as O
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

B, CIKTI, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
assert MOD in ("ana", "ek")
S3 = pd.read_csv(os.path.join(B, "S_otuzt.csv"))
S4 = pd.read_csv(os.path.join(B, "S_rpcwby.csv"))
G = pd.read_csv(os.path.join(B, "gecis_hucre.csv")).set_index("hucre")
t = pd.concat([S3[S3.model == "T1-sig"], S4[S4.model == "T1-sig"]])
assert t.cozuldu.all()

SERIT = dict(facecolor="none", edgecolor="#8a8a8a", hatch="////", lw=0)


def stil(h):
    if h in O.P4_RENK:
        return O.P4_RENK[h], O.P4_ISARET[h], True
    g = "CC" if h == "CC2" else h
    return O.GRUP_RENK[g], O.GRUP_ISARET[g], h != "CC2"


umax = max(2.45, t.u.max() + 0.08)
umin = min(-0.08, t.u.min() - 0.04)
ylo, yhi = min(-10.0, np.floor(t.e.min()) - 3), np.ceil(t.e.max()) + 8

if MOD == "ana":
    fig = plt.figure(figsize=(O.GENISLIK, 187 * O.MM))
    gs = fig.add_gridspec(3, 2, left=0.085, right=0.985, bottom=0.185, top=0.97,
                          wspace=0.07, hspace=0.20)
    yer = {"BCNP": (0, 0), "BCNP1s": (0, 1), "BCR": (1, 0),
           "BOOST": (1, 1), "CC": (2, 0), "CC2": (2, 1)}
    son_satir, ad = 2, "Fig6"
else:
    fig = plt.figure(figsize=(O.GENISLIK, 84 * O.MM))
    gs = fig.add_gridspec(1, 2, left=0.085, right=0.985, bottom=0.385, top=0.93, wspace=0.07)
    yer = {"T1": (0, 0), "T2": (0, 1)}
    son_satir, ad = 0, "FigS1"

axlar = {}
ilk = None
for h, (i, j) in yer.items():
    ax = fig.add_subplot(gs[i, j], sharex=ilk, sharey=ilk)
    ilk = ilk or ax
    axlar[h] = ax

for h, ax in axlar.items():
    O.bantlar(ax, umin, umax, etiket=False)
    O.bes_cizgileri(ax)
    renk, isaret, dolu = stil(h)
    d = t[t.hucre == h].sort_values("kontrol_sira")
    ks = d.kontrol_sira.to_numpy()
    uu, ee = d.u.to_numpy(), d.e.to_numpy()
    for k in range(len(d) - 1):
        bitisik = ks[k + 1] - ks[k] == 1
        ax.plot(uu[k:k + 2], ee[k:k + 2], color=renk, lw=1.0 if bitisik else 0.9,
                ls="-" if bitisik else (0, (1, 1.2)), zorder=3)
        if not bitisik:
            eksik = ", ".join(str(int(x)) for x in range(int(ks[k]) + 1, int(ks[k + 1])))
            ax.annotate(f"check-up\n{eksik} missing", xy=(uu[k:k + 2].mean(), ee[k:k + 2].mean()),
                        xytext=(-0.05 if h == "T1" else 0.22, 32 if h == "T1" else 22),
                        fontsize=8, color=O.INK2, ha="left", va="center",
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9),
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#777777"))
    ax.scatter(uu, ee, s=22 * O.BOY[isaret], marker=isaret, facecolor=renk if dolu else "white",
               edgecolor="white" if dolu else renk, linewidth=0.4 if dolu else 1.0, zorder=4)
    g = G.loc[h]
    sk = d[d.kontrol_sira == g.son_kabul_kontrol]
    ax.scatter(sk.u, sk.e, s=80, marker="o", facecolor="none", edgecolor=O.INK, lw=0.9, zorder=5)
    if pd.notna(g.baslangic_kontrol):
        bs = d[d.kontrol_sira == int(g.baslangic_kontrol)]
        assert len(bs) == 1 and abs(bs.u.iloc[0] - g.u_baslangic) < 1e-9, h
        ax.axvspan(g.u_son_kabul, g.u_baslangic, zorder=0.7, **SERIT)
        ax.scatter(bs.u, bs.e, s=80, marker="s", facecolor="none", edgecolor=O.INK, lw=0.9,
                   zorder=5)
        ax.annotate(f"onset: check-up {int(g.baslangic_kontrol)}\n"
                    f"$u$ = {O.virgul(g.u_baslangic, 2)}, $e$ = {O.virgul_isaretli(bs.e.iloc[0], 2)}",
                    xy=(bs.u.iloc[0], bs.e.iloc[0]),
                    xytext=(1.40, 14) if h in ("BCNP1s", "BOOST", "CC") else (1.40, 11) if h == "T1" else (1.33, 46),
                    fontsize=8, ha="left", va="center", color=O.INK, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555"))
    else:
        ax.text(0.97, 0.55, "no sustained exceedance", transform=ax.transAxes, ha="right", va="center",
                fontsize=8, color=O.INK)
    ax.text(0.03, 0.80, f"last pass: check-up {int(g.son_kabul_kontrol)}\n"
                        f"$u$ = {O.virgul(g.u_son_kabul, 2)}",
            transform=ax.transAxes, ha="left", va="center", fontsize=8, color=O.INK, zorder=6,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9))
    grup = " (group CC)" if h in ("CC", "CC2") else ""
    ax.set_title(f"{h}{grup}", fontsize=8, loc="left", pad=3)
    ax.tick_params(labelsize=8)
    i, j = yer[h]
    if j != 0:
        ax.tick_params(labelleft=False)
    if i != son_satir:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("$u = \\ln(R_\\mathrm{L}/R_\\mathrm{L0})$", labelpad=1)
    if j == 0:
        ax.set_ylabel("$e$ (%)", labelpad=1)
    O.eksen_virgul(ax)

ilk.set_xlim(umin, umax)
ilk.set_ylim(ylo, yhi)
ilk.set_yticks([0, 20, 40, 60])
ilk.set_xticks([0, 0.5, 1, 1.5, 2])
h = [Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec=O.INK, mew=0.9),
     Line2D([], [], ls="", marker="s", ms=8, mfc="none", mec=O.INK, mew=0.9),
     Patch(**SERIT),
     Line2D([], [], color="#444444", lw=0.7, ls=(0, (4, 2))),
     Patch(facecolor=O.BANT_GOLGE["sig"], edgecolor="#9a9a9a", lw=0.4),
     Patch(facecolor="white", edgecolor="#9a9a9a", lw=0.4),
     Patch(facecolor=O.BANT_GOLGE["derin"], edgecolor="#9a9a9a", lw=0.4)]
lab = ["last pass before onset ($|e|$ ≤ 5)",
       "onset of sustained exceedance ($|e|$ > 5 at two consecutive check-ups)",
       "between last pass and onset",
       "$e$ = ±5",
       "shallow band (0.2 ≤ $u$ < 0.6)", "middle band (0.6 ≤ $u$ < 0.8)", "deep band ($u$ ≥ 0.8)"]
fig.legend(h, lab, loc="lower left", bbox_to_anchor=(0.0, 0.0),
           ncol=2, frameon=False, fontsize=8, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
O.kaydet(fig, CIKTI, ad)
