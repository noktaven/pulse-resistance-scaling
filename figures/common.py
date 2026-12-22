"""Style and drawing functions shared by the figure scripts.
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.unicode_minus": True,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
})

MM = 1 / 25.4
GEN_MM = 150
GENISLIK = GEN_MM * MM

INK = "#191919"
INK2 = "#555555"
IZGARA = "#e7e7e7"

PAKET_RENK = ["#00457C", "#E69F00", "#00916B", "#C44E00", "#56B4E9", "#93478A"]
PAKET_ISARET = ["o", "s", "^", "D", "v", "P"]
BOY = {"o": 1.0, "s": 0.95, "^": 1.3, "v": 1.3, "D": 0.9, "P": 1.6}
GRUP_SIRA = ["BCNP", "BCNP1s", "BCR", "BOOST", "CC"]
GRUP_RENK = {"BCNP": "#00457C", "BCNP1s": "#E69F00", "BCR": "#00916B",
             "BOOST": "#C44E00", "CC": "#93478A"}
GRUP_ISARET = {"BCNP": "o", "BCNP1s": "s", "BCR": "^", "BOOST": "D", "CC": "v"}
GRUP_CIZGI = {"BCNP": "-", "BCNP1s": (0, (6, 1.5, 1, 1.5)), "BCR": (0, (1, 1.2)),
              "BOOST": (0, (6, 1.5, 1, 1.5, 1, 1.5)), "CC": "-", "CC2": (0, (4, 2))}
P4_RENK = {"T1": "#333333", "T2": "#8a8a8a"}
P4_ISARET = {"T1": "o", "T2": "s"}

BILGI_SIRA = ["A", "B", "C", "D"]
BILGI_AD = {
    "A": "Aged $R_\\mathrm{L}$ only at the target",
    "B": "Aged $R_\\mathrm{L}$ plus fresh $R_\\mathrm{L0}$ and $R_\\mathrm{H0}$ at the target",
    "C": "Additionally the target’s fresh multi-current pulse resistances",
    "D": "Additionally the 1 s value of the same low-current pulse",
}
BILGI_RENK = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73", "D": "#CC79A7"}

BANT_GOLGE = {"sig": "#eeeeee", "orta": "#ffffff", "derin": "#e2e2e2"}
SINIRLAR = (0.2, 0.6, 0.8)


def virgul(x, nd=None):
    if nd is None:
        s = f"{x:g}"
    else:
        from decimal import Decimal, ROUND_HALF_UP
        q = Decimal(1).scaleb(-nd)
        s = str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))
    return s.replace("-", "\u2212")


def virgul_isaretli(x, nd=2):
    s = virgul(x, nd)
    return s if x < 0 else "+" + s


def virgul_bicim(nd=None):
    def f(x, pos):
        if abs(x) < 1e-12:
            x = 0.0
        if nd is None:
            s = f"{x:.6g}"
        else:
            s = f"{x:.{nd}f}"
        return s.replace("-", "\u2212")
    return FuncFormatter(f)


def eksen_virgul(ax, xnd=None, ynd=None):
    ax.xaxis.set_major_formatter(virgul_bicim(xnd))
    ax.yaxis.set_major_formatter(virgul_bicim(ynd))


def bantlar(ax, umin, umax, etiket=True, etiket_y=0.985, golge=True):
    if golge:
        ax.axvspan(0.2, 0.6, color=BANT_GOLGE["sig"], zorder=0, lw=0)
        ax.axvspan(0.8, max(umax, 0.8), color=BANT_GOLGE["derin"], zorder=0, lw=0)
    for s in SINIRLAR:
        ax.axvline(s, color="#9a9a9a", lw=0.6, ls=(0, (2, 1.5)), zorder=0.5)
    if etiket:
        tr = ax.get_xaxis_transform()
        for ad, x in (("shallow", 0.4), ("middle", 0.7), ("deep", None)):
            if x is None:
                x = 0.8 + min(0.25, (umax - 0.8) / 2) if umax > 1.0 else (0.8 + umax) / 2
            if x > umax:
                continue
            ax.text(x, etiket_y, ad, transform=tr, ha="center", va="top",
                    fontsize=8, color=INK2, zorder=5)


def bes_cizgileri(ax, renk="#444444"):
    for y in (-5, 5):
        ax.axhline(y, color=renk, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.axhline(0, color="#bbbbbb", lw=0.5, zorder=0.6)


def ust_eksen_oran(ax, ekstra=()):
    sec = ax.secondary_xaxis("top", functions=(lambda u: _exp(u), lambda r: _log(r)))
    ticks = [1.0, math.exp(0.2), math.exp(0.6), math.exp(0.8)] + list(ekstra)
    sec.set_xticks(ticks)
    labels = []
    for t in ticks:
        if abs(t - 1) < 1e-9:
            labels.append("1")
        elif t in ekstra:
            labels.append(virgul(t))
        else:
            labels.append(virgul(t, 2))
    sec.set_xticklabels(labels)
    sec.tick_params(labelsize=8, length=2)
    sec.set_xlabel("$R_\\mathrm{L}/R_\\mathrm{L0}$", fontsize=8, labelpad=3)
    return sec


def _exp(u):
    import numpy as np
    return np.exp(u)


def _log(r):
    import numpy as np
    r = np.asarray(r, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.where(r > 0, r, np.nan))


KURAL = {
    "L": ("Direct use", "A", "yok"),
    "HaL-sig": ("Linear relation, shallow records", "A", "kal"),
    "HaL-tum": ("Linear relation, all ages", "A", "kal"),
    "F1-O-sig": ("$R_\\mathrm{L}$-only Butler–Volmer form, shallow records", "A", "kal"),
    "F1-O-tum": ("$R_\\mathrm{L}$-only Butler–Volmer form, all ages", "A", "kal"),
    "F1-O-neg": ("$R_\\mathrm{L}$-only Butler–Volmer form, unconstrained series resistance, all ages", "A", "kal"),
    "TAFEL-D-sig": ("Tafel form, from other units, shallow records", "A", "kal"),
    "TAFEL-D-tum": ("Tafel form, from other units, all ages", "A", "kal"),
    "USTEL-D-sig": ("Exponential form, from other units, shallow records", "A", "kal"),
    "USTEL-D-tum": ("Exponential form, from other units, all ages", "A", "kal"),
    "H0": ("Fresh value without update", "B", "yok"),
    "K1": ("Proportional scaling", "B", "yok"),
    "TOPLAM": ("Additive correction", "B", "yok"),
    "T1-sig": ("Power-law scaling, shallow records (main rule)", "B", "kal"),
    "T1-tum": ("Power-law scaling, all ages", "B", "kal"),
    "T2-sig": ("Curved scaling, shallow records", "B", "kal"),
    "T2-tum": ("Curved scaling, all ages", "B", "kal"),
    "DOG-sig": ("Sloped additive correction, shallow records", "B", "kal"),
    "DOG-tum": ("Sloped additive correction, all ages", "B", "kal"),
    "T1-akt": ("Power-law scaling, exponent from 30T discharge pulses", "B", "akt"),
    "T2-akt": ("Curved scaling, coefficients from 30T discharge pulses", "B", "akt"),
    "F1-0": ("Fresh-curve Butler–Volmer form", "C", "yok"),
    "TAFEL-T": ("Tafel form, from the fresh curve", "C", "yok"),
    "USTEL-T": ("Exponential form, from the fresh curve", "C", "yok"),
    "F1-aL-0-sig": ("Shared-scale Butler–Volmer form, shallow records", "C", "kal"),
    "F1-aL-0-tum": ("Shared-scale Butler–Volmer form, all ages", "C", "kal"),
    "F1-g-sig": ("Butler–Volmer form with age-dependent series resistance, shallow records", "C", "kal"),
    "F1-g-tum": ("Butler–Volmer form with age-dependent series resistance, all ages", "C", "kal"),
    "PAT-SOH-sig": ("Patent form, capacity-based, shallow records", "C", "kal"),
    "PAT-SOH-tum": ("Patent form, capacity-based, all ages", "C", "kal"),
    "PAT-u-sig": ("Patent form, u-based, shallow records", "C", "kal"),
    "PAT-u-tum": ("Patent form, u-based, all ages", "C", "kal"),
    "PAT-ortuk": ("Patent form, implicit variant, all ages", "C", "kal"),
    "IKI-sig": ("Two-contribution rule, shallow records", "D", "kal"),
    "IKI-tum": ("Two-contribution rule, all ages", "D", "kal"),
}

KAL_AD = {
    "kal": "coefficients from aged $R_\\mathrm{H}$ measurements of the other units",
    "yok": "uncalibrated",
    "akt": "exponent or coefficients from 30T discharge pulses",
}


def kural_sirasi(df, sira_sutunu):
    bilinmeyen = sorted(set(df.model) - set(KURAL))
    assert not bilinmeyen, f"unknown rule: {bilinmeyen}"
    d = df.copy()
    d["grup"] = d.model.map(lambda m: KURAL[m][1])
    d["kal"] = d.model.map(lambda m: KURAL[m][2])
    out = []
    for g in BILGI_SIRA:
        dg = d[d.grup == g].sort_values(sira_sutunu, kind="mergesort")
        if len(dg) == 0:
            continue
        out.append(("baslik", g))
        for _, r in dg.iterrows():
            out.append(("kural", r))
    return out


def cubuk(ax, y, deger, grup, kal, h=0.72, sol=0.0):
    renk = BILGI_RENK[grup]
    if kal == "kal":
        ax.barh(y, deger - sol, left=sol, height=h, color=renk, edgecolor=renk, lw=0.5, zorder=3)
    elif kal == "yok":
        ax.barh(y, deger - sol, left=sol, height=h, color="white", edgecolor=renk, lw=0.9, zorder=3)
    else:
        ax.barh(y, deger - sol, left=sol, height=h, color="white", edgecolor=renk, lw=0.7,
                hatch="//////", zorder=3)


BOL = {
    "F1-O-neg": "form, unconstrained|series",
    "F1-g-sig": "with age-dependent|series",
    "F1-g-tum": "with age-dependent|series",
    "T1-akt": "exponent|from",
    "T2-akt": "coefficients|from",
}
BASLIK_BOL = {"C": "fresh|multi-current", "D": "value|of"}


def _bol(s, kural):
    if kural is None:
        return s
    a, b = kural.split("|")
    assert s.count(f"{a} {b}") == 1, (s, kural)
    return s.replace(f"{a} {b}", f"{a}\n{b}")


def satir_ad(model):
    return _bol(KURAL[model][0], BOL.get(model))


def satir_yerlesim(satirlar, tek=3.5, cift=6.6, b_tek=4.8, b_cift=7.9):
    y, out = 0.0, []
    for tur, r in satirlar:
        if tur == "baslik":
            h = b_cift if r in BASLIK_BOL else b_tek
            out.append((tur, r, y + h / 2 + 0.3))
        else:
            h = cift if r.model in BOL else tek
            out.append((tur, r, y + h / 2))
        y += h
    return out, y


def grup_basligi(fig, ax, g, y, x_mm):
    import matplotlib.transforms as mt
    tr = mt.blended_transform_factory(fig.dpi_scale_trans, ax.transData)
    ax.scatter([(x_mm + 1.2) * MM], [y], s=26, marker="s", color=BILGI_RENK[g], transform=tr,
               clip_on=False, zorder=5)
    ax.text((x_mm + 3.6) * MM, y, _bol(BILGI_AD[g], BASLIK_BOL.get(g)), transform=tr, ha="left",
            va="center", fontsize=8, fontweight="bold", color=INK, linespacing=1.05)


def kal_gosterge(ax, bol=False, **kw):
    from matplotlib.patches import Patch
    h = [Patch(facecolor="#777777", edgecolor="#777777", lw=0.5),
         Patch(facecolor="white", edgecolor="#777777", lw=0.9),
         Patch(facecolor="white", edgecolor="#777777", lw=0.7, hatch="//////")]
    ad = dict(KAL_AD)
    if bol:
        ad["kal"] = ad["kal"].replace(" measurements", "\nmeasurements")
        ad["akt"] = ad["akt"].replace(" from", "\nfrom")
    return ax.legend(h, [ad["kal"], ad["yok"], ad["akt"]], **kw)


def kaydet(fig, klasor, ad):
    import os
    os.makedirs(klasor, exist_ok=True)
    fig.canvas.draw()
    png = os.path.join(klasor, ad + ".png")
    pdf = os.path.join(klasor, ad + ".pdf")
    fig.savefig(png, dpi=600)
    fig.savefig(pdf)
