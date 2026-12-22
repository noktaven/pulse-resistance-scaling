"""Figure 5: 30T set, error of the 35 rule variants in the deep and shallow bands.

Usage: python fig_5.py <summary folder> <output folder> <results folder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as O
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

T, CIKTI = sys.argv[1], sys.argv[2]
DD = pd.read_csv(os.path.join(T, "rules_30T_deep.csv"))
DS = pd.read_csv(os.path.join(T, "rules_30T_shallow.csv"))
assert (DD.bant == "derin").all() and (DS.bant == "sig").all()
if len(sys.argv) > 3:
    KT = pd.read_csv(os.path.join(sys.argv[3], "karsilastirma.csv"))
    KT = KT[KT.parca == "otuzt"]
    for tablo, bant, sutunlar in ((DD, "derin", ("E", "s")), (DS, "sig", ("E",))):
        k = KT[KT.bant == bant].set_index("model")
        for s_ad in sutunlar:
            tam = tablo.model.map(k[s_ad])
            assert (tam - tablo[s_ad]).abs().max() < 1e-4, (bant, s_ad)
            tablo[s_ad] = tam.to_numpy()
assert set(DD.model) == set(DS.model)
sig = DS.set_index("model")
satirlar = O.kural_sirasi(DD, "E")
ADAY = "T2-tum"
N_DERIN = int(DD.n_ortak.max())
N_SIG = int(DS.n_ortak.max())

yer, YUK = O.satir_yerlesim(satirlar, tek=3.45, cift=6.5, b_tek=4.4, b_cift=7.6)
ALT, USTB = 26.5, 12.5
YUKS = YUK + ALT + USTB
fig = plt.figure(figsize=(O.GENISLIK, YUKS * O.MM))


def eksen(x0, gen, **kw):
    return fig.add_axes([x0 / O.GEN_MM, ALT / YUKS, gen / O.GEN_MM, YUK / YUKS], **kw)


axa = eksen(66, 37.7)
axb = eksen(106.8, 15.3, sharey=axa)
axc = eksen(125, 22.8, sharey=axa)
axa.set_ylim(YUK, 0)

yt, yl = [], []
for tur, r, y in yer:
    if tur == "baslik":
        O.grup_basligi(fig, axa, r, y, 0.6)
        continue
    m = r.model
    O.cubuk(axa, y, r.E, r.grup, r.kal, h=2.5)
    etiket = O.virgul(r.E, 2)
    if int(r.n_ortak) < N_DERIN:
        etiket += f" ({int(r.n_ortak)}/{N_DERIN} pairs)"
    zemin = dict(boxstyle="square,pad=0.03", fc="white", ec="none")
    axa.text(max(r.E + 1.4, 7.6), y, etiket, va="center", ha="left", fontsize=8, color=O.INK, zorder=6,
             bbox=zemin)
    renk = O.BILGI_RENK[r.grup]
    axb.plot([0, r.s], [y, y], color=renk, lw=1.0, zorder=3, solid_capstyle="butt")
    if r.kal == "kal":
        axb.scatter([r.s], [y], s=16, color=renk, edgecolor=renk, zorder=4)
    else:
        axb.scatter([r.s], [y], s=16, color="white", edgecolor=renk, lw=0.9, zorder=4,
                    hatch="//////" if r.kal == "akt" else None)
    rs = sig.loc[m]
    O.cubuk(axc, y, rs.E, r.grup, r.kal, h=2.5)
    assert int(rs.n_ortak) == N_SIG, m
    axc.text(max(rs.E + 0.8, 5.9), y, O.virgul(rs.E, 2), va="center", ha="left", fontsize=8, zorder=6,
             bbox=zemin, color=O.INK)
    if m == ADAY:
        for ax in (axa, axb, axc):
            ax.axhspan(y - 1.72, y + 1.72, color="#000000", alpha=0.10, lw=0, zorder=0.5)
    yt.append(y)
    ad = O.satir_ad(m)
    if m == ADAY:
        ad += " (pre-selected candidate)"
    yl.append(ad)

axa.set_yticks(yt)
axa.set_yticklabels(yl, fontsize=8, linespacing=1.0)
axa.tick_params(axis="y", length=0, pad=2.5)
for ax in (axb, axc):
    ax.tick_params(axis="y", length=0, labelleft=False)

xa = float(np.ceil((DD.E.max() + 12) / 10) * 10)
axa.set_xlim(0, xa)
for x in (5, 6):
    axa.axvline(x, color="#333333", lw=0.7, ls=(0, (4, 2)) if x == 5 else (0, (1, 1.3)), zorder=4)
axa.text(5, -0.6, "5%", ha="right", va="bottom", fontsize=8, color="#333333")
axa.text(6.6, -0.6, "6%", ha="left", va="bottom", fontsize=8, color="#333333")
axa.set_xlabel("$E$ (%)")

sm = float(np.ceil(max(abs(DD.s.min()), DD.s.max()) / 10) * 10 + 5)
axb.set_xlim(-sm, sm)
axb.axvline(0, color="#999999", lw=0.6, zorder=1)
for x in (-5, 5):
    axb.axvline(x, color="#333333", lw=0.6, ls=(0, (4, 2)), zorder=2)
axb.set_xlabel("$s$ (%)")
axb.text(-sm, -0.6, "under", ha="left", va="bottom", fontsize=8, color=O.INK2)
axb.text(sm, -0.6, "over", ha="right", va="bottom", fontsize=8, color=O.INK2)

xc = 40.0
assert DS.E.max() < 29
axc.set_xlim(0, xc)
axc.axvline(5, color="#333333", lw=0.7, ls=(0, (4, 2)), zorder=4)
axc.set_xlabel("$E$ (%)")
for ax, x0, ad in ((axa, 0, f"(a) Deep band\n({N_DERIN} pairs): $E$"), (axb, -sm, "(b) Deep\nband: $s$"),
                   (axc, 0, f"(c) Shallow band\n({N_SIG} pairs): $E$")):
    ax.text(x0, -4.6, ad, ha="left", va="bottom", fontsize=8, linespacing=1.15)

for ax in (axa, axb, axc):
    ax.xaxis.set_major_formatter(O.virgul_bicim())
    ax.xaxis.grid(True, color=O.IZGARA, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axb.set_xticks([-60, 0, 60])
axc.set_xticks([0, 10, 20, 30])
axa.set_xticks([0, 20, 40, 60, 80])
O.kal_gosterge(fig, loc="lower left", frameon=False, handlelength=1.6, ncol=1,
               bbox_to_anchor=(0.0, 0.0), title="Bar fill (marker fill in panel (b) has the same meaning)",
               alignment="left", borderaxespad=0.1, labelspacing=0.3)
O.kaydet(fig, CIKTI, "Fig5")
