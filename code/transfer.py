"""Exponent and coefficients taken from the 30T discharge pulses (article, table S5).

Usage: python transfer.py <30T_discharge_pulses.csv> <output folder>
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules as M
import cases as PC

DUZ = [4.0, 8.0, 11.5]
GRUPLAR = PC.BIRIMLER['otuzt']


def oku(src):
    A = pd.read_csv(src)
    A['grup'] = A.prot.replace({'CC2': 'CC'})
    return A


def tablo(A, soc, s, lv, haric=None):
    """Pairs of the 1C pulse and the pulse at level lv."""
    B = A[(A.soc_nom == soc) & (A.gecerli == 1)]
    if haric:
        B = B[B.grup != haric]
    B = B.sort_values(['prot', 'cyc', 'duzey', 'sira']).groupby(['prot', 'cyc', 'duzey']).head(1)
    col = 'R_%ss' % s; icol = 'I_med' if s == '10' else 'I_med1s'
    P = B.pivot_table(index=['prot', 'grup', 'cyc'], columns='duzey', values=col, aggfunc='first') / 1000.0
    I = B.pivot_table(index=['prot', 'grup', 'cyc'], columns='duzey', values=icol, aggfunc='first').abs()
    sira = {(h, c): i + 1 for h, g in A.groupby('prot') for i, c in enumerate(sorted(g.cyc.unique()))}
    W = pd.DataFrame(dict(hucre=P.index.get_level_values(0), birim=P.index.get_level_values(1),
                          kontrol=P.index.get_level_values(2),
                          kontrol_sira=[sira[(h, c)] for h, c in zip(P.index.get_level_values(0), P.index.get_level_values(2))],
                          L=P[1.0].values, H=P[lv].values, IL=I[1.0].values, IH=I[lv].values))
    W['vL'] = M.O.VT2; W['vH'] = M.O.VT2
    KAP = A.groupby(['prot', 'cyc']).kap_Ah.first().to_dict()
    W['kap'] = [KAP.get((h, c), np.nan) for h, c in zip(W.hucre, W.kontrol)]
    W = W[np.isfinite(W.L) & np.isfinite(W.H)]
    ilk = pd.Series(P.index.get_level_values(2), index=P.index.get_level_values(0)).groupby(level=0).min()
    eksik = [h for h in W.hucre.unique() if W[W.hucre == h].kontrol.min() != ilk[h]]
    W = W[~W.hucre.isin(eksik)]
    Wt = PC.tabanla(W, 'B1')
    FZn = {}
    for h in Wt.hucre.unique():
        c0 = ilk[h]
        r = P.loc[(h, slice(None), c0)].iloc[0]; ii = I.loc[(h, slice(None), c0)].iloc[0]
        FZn[h] = (ii.values.astype(float), r.values.astype(float))
    return Wt, FZn


def egri(Wt):
    """Coefficients of one curve."""
    nr = Wt[~Wt.ref]
    sg = nr[(nr.u > 0) & (nr.u < M.SIG_UST)]
    a, b = M._ab(nr.u, nr.v)
    return dict(beta_sig=M._beta(sg.u, sg.v), beta=M._beta(nr.u, nr.v), a=a, b=b, n=len(nr), u_max=float(nr.u.max()))


def aktar(E, soc, s, oran, haric=''):
    """Interpolates the coefficients over ln(current ratio)."""
    x = E[(E.soc == soc) & (E.sure_s == int(s)) & (E.haric.fillna('') == (haric or ''))].sort_values('oran')
    r = float(np.clip(oran, x.oran.min(), x.oran.max()))
    lr = np.log(x.oran.values)
    return {k: float(np.interp(np.log(r), lr, x[k].values)) for k in ('beta_sig', 'beta', 'a', 'b')}, r


def analog_anahtar(parca, dilim_ad, dilim):
    yonL, IL = dilim['L']; _, IH = dilim['H']
    oran = IH / IL if parca != 'rpcwby' else 15.0 / 3.0
    soc = 50
    if parca == 'otuzt':
        soc = 50 if dilim['soc'][1] >= 50 else 20
    return soc, int(dilim['sure']), oran


def aktarim_tablosu(E):
    """Coefficients for every dataset and case; for the 30T set without the discharge pulses of the target group."""
    rows = []
    for parca in PC.BIRINCIL:
        for ad, dil in [('birincil', PC.BIRINCIL[parca])] + PC.ikincil_dilimler(parca):
            soc, s, oran = analog_anahtar(parca, ad, dil)
            harl = [''] + (GRUPLAR if parca == 'otuzt' else [])
            for h in harl:
                d, r = aktar(E, soc, s, oran, h)
                rows.append(dict(parca=parca, dilim=ad, haric=h, analog_soc=soc, analog_sure_s=s, oran_istenen=oran, oran_kullanilan=r, **d))
    return pd.DataFrame(rows)


def aktarim_sozluk(AKT, parca, dilim):
    """Coefficients of one case as used by rules.birim_disi."""
    x = AKT[(AKT.parca == parca) & (AKT.dilim == dilim)]
    if not len(x):
        return None
    if parca == 'otuzt':
        return {r.haric: dict(beta_sig=r.beta_sig, a=r.a, b=r.b) for r in x.itertuples() if r.haric}
    r = x[x.haric.fillna('') == ''].iloc[0]
    return dict(beta_sig=r.beta_sig, a=r.a, b=r.b)


def main():
    kaynak, cikti = sys.argv[1:3]
    os.makedirs(cikti, exist_ok=True)
    A = oku(kaynak)
    EG, KR = [], []
    for soc in (50, 20):
        for s in ('10', '1'):
            for lv in DUZ:
                for h in [''] + GRUPLAR:
                    Wt, FZn = tablo(A, soc, s, lv, h or None)
                    EG.append(dict(soc=soc, sure_s=int(s), H_C=lv, oran=lv, haric=h, n_hucre=Wt.hucre.nunique(), **egri(Wt)))
                    if h:
                        continue
                    S, _ = M.birim_disi(Wt, FZ=M.taze_hepsi(FZn), modeller=['L', 'K1', 'TOPLAM', 'T1-sig', 'T1-tum', 'T2-tum', 'T2-sig', 'DOG-sig', 'F1-0', 'F1-O-tum'])
                    k1 = M.karar_I1(S, Wt, GRUPLAR); k2 = M.karar_I2(S, Wt, GRUPLAR); k3 = M.karar_I3(S, Wt)
                    k4 = M.karar_isaret(S, Wt, GRUPLAR, 'F1-0', -1); k5 = M.karar_isaret(S, Wt, GRUPLAR, 'K1', +1)
                    _, z2 = M.gecis_grup(M.gecis_hucre(S), GRUPLAR)
                    KR.append(dict(soc=soc, sure_s=int(s), H_C=lv, I1=k1['hukum'], I1_E=k1['E'], I2=k2['hukum'], I2_Esig=k2['E_sig'],
                                   I2_Ederin=k2['E_derin'], I2_nyon=k2.get('n_yon'), I3=k3['hukum'], I3_E=k3['E'], I3_5=k3['hukum_5'],
                                   I4=k4['hukum'], I4_s=k4['s'], I5=k5['hukum'], I5_s=k5['s'], Z2=z2['hukum'], Z2_bantta=z2['n_bantta'],
                                   Z2_dis=z2['n_kesin_disarida'], kapsam=k2['kapsam_eksik']))
    E = pd.DataFrame(EG)
    E.to_csv(os.path.join(cikti, '30T_discharge_curves.csv'), index=False)
    aktarim_tablosu(E).to_csv(os.path.join(cikti, 'aktarim.csv'), index=False)
    pd.DataFrame(KR).to_csv(os.path.join(cikti, '30T_discharge_expectations.csv'), index=False)


if __name__ == '__main__':
    main()
