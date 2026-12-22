"""Figure 3: Kokam set, shallow band, error of the 35 rule variants.

Usage: python fig_3.py <summary folder> <output folder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as O
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

T, CIKTI = sys.argv[1], sys.argv[2]
D = pd.read_csv(os.path.join(T, "rules_kokam_shallow.csv"))
assert (D.bant == "sig").all()
satirlar = O.kural_sirasi(D, "E")

yer, YUK = O.satir_yerlesim(satirlar)
SOL, SAG, ALT, USTB = 66, 3, 11, 5
YUKS = YUK + ALT + USTB
fig = plt.figure(figsize=(O.GENISLIK, YUKS * O.MM))
ax = fig.add_axes([SOL / O.GEN_MM, ALT / YUKS, (O.GEN_MM - SOL - SAG) / O.GEN_MM, YUK / YUKS])
ax.set_ylim(YUK, 0)
yt, yl = [], []
for tur, r, y in yer:
    if tur == "baslik":
        O.grup_basligi(fig, ax, r, y, 0.6)
        continue
    O.cubuk(ax, y, r.E, r.grup, r.kal, h=2.5)
    ax.text(r.E + 0.45, y, O.virgul(r.E, 2), va="center", ha="left", fontsize=8, color=O.INK,
            zorder=6, bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none"))
    assert int(r.n_ortak) == 133, r.model
    yt.append(y)
    yl.append(O.satir_ad(r.model))
ax.set_yticks(yt)
ax.set_yticklabels(yl, fontsize=8, linespacing=1.0)
ax.tick_params(axis="y", length=0, pad=2.5)
xmax = float(np.ceil((D.E.max() + 3) / 5) * 5)
ax.set_xlim(0, xmax)
ax.axvline(5, color="#333333", lw=0.8, ls=(0, (4, 2)), zorder=4)
ax.text(5, -0.6, "5%", ha="center", va="bottom", fontsize=8, color="#333333")
ax.set_xlabel("$E$, mean unit error (%)")
ax.xaxis.grid(True, color=O.IZGARA, lw=0.5, zorder=0)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.xaxis.set_major_formatter(O.virgul_bicim())
lg = O.kal_gosterge(ax, bol=True, loc="upper right", frameon=True, handlelength=1.6,
                    borderaxespad=0.0, borderpad=0.2, title="Bar fill", alignment="left")
lg.get_frame().set(facecolor="white", edgecolor="none", alpha=1)
O.kaydet(fig, CIKTI, "Fig3")
