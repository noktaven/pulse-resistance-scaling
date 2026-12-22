"""Two further rules: power-law scaling with an external exponent and the fixed-share Butler-Volmer form
(article, table 9, section S8 and table S19).

Usage: python external_rules.py <output.csv>
Table S19 uses "fixed share" for the Kokam set and "fixed share, fresh fit at the currents of the first check-up" for the others.
"""
import os
import sys

import numpy as np
import pandas as pd

KOK = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

R_G, F = 8.314462618, 96485.33212
BETA = {"external exponent": 0.8063, "exponent, XJTU only": 0.8156, "exponent, Oxford only": 0.7969}
BANTLAR = (("sig", 0.2, 0.6), ("orta", 0.6, 0.8), ("derin", 0.8, 99.0))


def ut(T):
    return 2 * R_G * T / F


def rct(I, I0, T):
    return ut(T) / I * np.arcsinh(I / (2 * I0))


def ikiye_bol(f, lo=1e-6, hi=1e4):
    a, b = np.log(lo), np.log(hi)
    if f(np.exp(a)) < 0 or f(np.exp(b)) > 0:
        return np.nan
    for _ in range(100):
        m = 0.5 * (a + b)
        if f(np.exp(m)) > 0:
            a = m
        else:
            b = m
    return float(np.exp(0.5 * (a + b)))


def sabit_pay(L0, H0, La, IL, IH, T=298.15, pay=0.5, IL0=None, IH0=None):
    """Fixed-share Butler-Volmer form: half of the increase in R_L goes to the series term. Falls back to proportional scaling if there is no solution."""
    IL0 = IL if IL0 is None else IL0
    IH0 = IH if IH0 is None else IH0
    d = L0 - H0
    if not (np.isfinite(d) and d > 0):
        return H0 * La / L0, False
    I0 = ikiye_bol(lambda a: (rct(IL0, a, T) - rct(IH0, a, T)) - d)
    if not np.isfinite(I0):
        return H0 * La / L0, False
    Rw = L0 - rct(IL0, I0, T)
    if Rw < 0:
        return H0 * La / L0, False
    Rw2 = Rw + pay * (La - L0)
    hedef = La - Rw2
    if not (np.isfinite(hedef) and hedef > 0):
        return H0 * La / L0, False
    I02 = ikiye_bol(lambda a: rct(IL, a, T) - hedef)
    if not np.isfinite(I02):
        return H0 * La / L0, False
    return float(Rw2 + rct(IH, I02, T)), True


def bant(u):
    for ad, lo, hi in BANTLAR:
        if lo <= u < hi:
            return ad
    return "alt"


def ozet(d, kol):
    g = d.groupby("birim")[kol]
    E = float(g.apply(lambda x: x.abs().median()).mean())
    s = float(g.median().mean())
    return E, s, int((d[kol].abs() > 5).sum()), len(d), d.birim.nunique()


def degerlendir(P, ad, T_set, satirlar, IL0H0=False):
    P = P.copy()
    P["bant"] = P.u.map(bant)
    P["e_proportional"] = 100 * (P.H0 * P.L / P.L0 / P.H - 1)
    for k, b in BETA.items():
        P["e_" + k] = 100 * (P.H0 * np.exp(b * P.u) / P.H - 1)
    for etiket, T, taze_akim in (("fixed share, 25 C", 298.15, False), ("fixed share", T_set, False),
                                 ("fixed share, fresh fit at the currents of the first check-up", 298.15, True)):
        if taze_akim and not IL0H0:
            continue
        t, c = [], []
        for r in P.itertuples():
            kw = dict(IL0=r.IL0, IH0=r.IH0) if taze_akim else {}
            p, ok = sabit_pay(r.L0, r.H0, r.L, r.IL, r.IH, T=T, **kw)
            t.append(p)
            c.append(ok)
        P["e_" + etiket] = 100 * (np.array(t) / P.H - 1)
        P["coz_" + etiket] = c
    for b in ("sig", "orta", "derin"):
        d = P[P.bant == b]
        if len(d) == 0:
            continue
        for kol in [c for c in P.columns if c.startswith("e_")]:
            E, s, asim, n, nb = ozet(d, kol)
            kural = kol[2:]
            kapsam = float(d["coz_" + kural].mean()) if ("coz_" + kural) in d else 1.0
            satirlar.append(dict(zip(("parca", "dilim", "taban"), ad.split(" | ")), bant=b, kural=kural, n=n, birim=nb, E=E, s=s, asim=asim,
                                 en_kucuk_e=float(d[kol].min()), en_buyuk_e=float(d[kol].max()),
                                 kapsam=kapsam))
    return P


def s_ciftleri(yol):
    S = pd.read_csv(yol)
    P = S[S.model == "K1"][["hucre", "birim", "kontrol_sira", "L", "H", "L0", "H0", "IL", "IH", "u"]].copy()
    return P.reset_index(drop=True)


def ikinci_taze(yol):
    """Second fresh-value definition: geometric mean of the first two check-ups."""
    C = pd.read_csv(yol).sort_values(["hucre", "kontrol_sira"])
    out = []
    for h, g in C.groupby("hucre"):
        g = g.reset_index(drop=True)
        if len(g) < 3:
            continue
        L0 = float(np.sqrt(g.L.iloc[0] * g.L.iloc[1]))
        H0 = float(np.sqrt(g.H.iloc[0] * g.H.iloc[1]))
        d = g.iloc[2:].copy()
        d["L0"], d["H0"] = L0, H0
        d["u"] = np.log(d.L / L0)
        out.append(d[["hucre", "birim", "kontrol_sira", "L", "H", "L0", "H0", "IL", "IH", "u"]])
    return pd.concat(out, ignore_index=True)


def kokam_dilim(D, dilim):
    """Pairs of a secondary case of the Kokam set, for both fresh-value definitions."""
    yonL, IL, yonH, IH, sutun, hedef = "bosalma", 5, "bosalma", 15, "R_10s_V0", 50.0
    if dilim == "1s":
        sutun = "R_1s_V0"
    elif dilim == "egim":
        sutun = "R_10s_egim"
    elif dilim == "L_0.2C":
        IL = 1
    elif dilim == "sarj_3C":
        yonL = yonH = "sarj"
    elif dilim.startswith("soc"):
        hedef = float(dilim[3:])
    Lp = D[(D.yon == yonL) & (D.I_nom_A == IL)].copy()
    Hp = D[(D.yon == yonH) & (D.I_nom_A == IH)].copy()
    Lp["anahtar"] = 100 * (1 - Lp.Ah_bos / 5.0)
    Lp["uzak"] = (Lp.anahtar - hedef).abs()
    sec = Lp.sort_values(["hucre", "kontrol_sira", "uzak", "sira_soc"]).groupby(["hucre", "kontrol_sira"]).head(1)
    sec = sec[sec.uzak <= 5.0]
    m = sec.merge(Hp, on=["hucre", "kontrol_sira", "sira_soc"], suffixes=("_L", "_H"))
    m = m[m[sutun + "_L"].notna() & m[sutun + "_H"].notna()]
    T0 = m[m.kontrol_sira == 0].set_index("hucre").T_on_L
    m = m[(m.T_on_L - m.hucre.map(T0)).abs() <= 3.0]
    P = pd.DataFrame(dict(hucre=m.hucre, birim=m.birim_L, kontrol_sira=m.kontrol_sira,
                          L=m[sutun + "_L"] / 1000.0, H=m[sutun + "_H"] / 1000.0,
                          IL=float(IL), IH=float(IH))).sort_values(["hucre", "kontrol_sira"])
    out = {}
    t = P[P.kontrol_sira == 0].set_index("hucre")
    A = P[P.kontrol_sira > 0].copy()
    A = A[A.hucre.isin(t.index)]
    A["L0"], A["H0"] = A.hucre.map(t.L), A.hucre.map(t.H)
    A["u"] = np.log(A.L / A.L0)
    out["ilk"] = A
    rows = []
    for h, g in P.groupby("hucre"):
        g = g.sort_values("kontrol_sira")
        if not ({0, 1} <= set(g.kontrol_sira)):
            continue
        L0 = float(np.sqrt(g[g.kontrol_sira == 0].L.iloc[0] * g[g.kontrol_sira == 1].L.iloc[0]))
        H0 = float(np.sqrt(g[g.kontrol_sira == 0].H.iloc[0] * g[g.kontrol_sira == 1].H.iloc[0]))
        d = g[g.kontrol_sira >= 2].copy()
        d["L0"], d["H0"] = L0, H0
        d["u"] = np.log(d.L / L0)
        rows.append(d)
    out["ikinci"] = pd.concat(rows, ignore_index=True)
    return out


def main():
    K = os.path.join(KOK, "tables", "results")
    satirlar = []
    T_SET = {"kokam": 293.15, "otuzt": 298.15, "a123": 298.15, "rpcwby": 298.15}

    for st in ("kokam", "otuzt", "a123", "rpcwby"):
        P = s_ciftleri(os.path.join(K, f"S_{st}.csv"))
        C = pd.read_csv(os.path.join(K, f"cift_ayrinti_{st}.csv"))
        t = C[C.ref].set_index("hucre")
        P["IL0"], P["IH0"] = P.hucre.map(t.IL), P.hucre.map(t.IH)
        degerlendir(P, f"{st} | birincil | B1", T_SET[st], satirlar, IL0H0=True)

    for st in ("kokam", "otuzt", "a123"):
        P = ikinci_taze(os.path.join(K, f"cift_ayrinti_{st}.csv"))
        degerlendir(P, f"{st} | birincil | B2", T_SET[st], satirlar)

    D = pd.read_csv(os.path.join(KOK, "tables", "pulses", "kokam_darbeler.csv"), low_memory=False)
    for dl in ("1s", "egim", "L_0.2C", "sarj_3C", "soc20", "soc30", "soc40", "soc60", "soc70", "soc80"):
        q = kokam_dilim(D, dl)
        degerlendir(q["ilk"], f"kokam | {dl} | B1", 293.15, satirlar)
        degerlendir(q["ikinci"], f"kokam | {dl} | B2", 293.15, satirlar)

    R = pd.DataFrame(satirlar)
    R.to_csv(sys.argv[1], index=False)


if __name__ == "__main__":
    main()
