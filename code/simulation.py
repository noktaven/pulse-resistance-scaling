"""Simulation reported in section S7: real low-current u values, high-current increase generated under four scenarios.

Usage: python simulation.py <folder with the pulse tables> <aktarim.csv> <output.csv> [replicates, default 200]
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules as M
import cases as PC
import transfer as AK

MODELLER = ['K1', 'T1-sig', 'T1-tum', 'T2-tum', 'T2-sig', 'T1-akt', 'T2-akt']
HETEROJEN = 0.20
TOHUM = 20261218


def cekim(W, f, sL, sH, rng, akt, het, B):
    """One replicate."""
    W = W.sort_values(['hucre', 'kontrol_sira']).reset_index(drop=True)
    ref = (W.groupby('hucre').cumcount() == 0).to_numpy()
    nL = rng.normal(0, sL, len(W)); nH = rng.normal(0, sH, len(W))
    hr = W.hucre.to_numpy()
    nL_ref = pd.Series(nL[ref], index=hr[ref]).reindex(hr).to_numpy(); nH_ref = pd.Series(nH[ref], index=hr[ref]).reindex(hr).to_numpy()
    u_obs = W.u.to_numpy(float)
    u_true = np.where(ref, 0.0, u_obs - (nL - nL_ref))
    carp = dict(zip(B, np.exp(rng.normal(0, het, len(B))) if het > 0 else np.ones(len(B))))
    k = W.birim.map(carp).fillna(1.0).to_numpy(float)
    v = np.where(ref, 0.0, k * f(u_true) + (nH - nH_ref))
    Z = W[['hucre', 'birim', 'kontrol_sira']].copy()
    Z['L'] = np.exp(u_obs); Z['H'] = np.exp(v); Z['IL'] = 1.0; Z['IH'] = 1.0; Z['vL'] = M.O.VT2; Z['vH'] = M.O.VT2
    Zt = PC.tabanla(Z, 'B1')
    S, _ = M.birim_disi(Zt, aktarim=akt, modeller=MODELLER)
    return S, Zt


def karar_ozet(S, Zt, B):
    k1 = M.karar_I1(S, Zt, B); k2 = M.karar_I2(S, Zt, B)
    return dict(I1=k1['hukum'], E_sig=k1['E'], I2=k2['hukum'], E_derin=k2['E_derin'], I3=M.karar_I3(S, Zt)['hukum'],
                I5=M.karar_isaret(S, Zt, B, 'K1', +1)['hukum'], Z2=M.gecis_grup(M.gecis_hucre(S), B)[1]['hukum'])


def main():
    girdi, aktarim, cikti = sys.argv[1:4]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    AKT = pd.read_csv(aktarim)
    rng = np.random.default_rng(TOHUM)
    rows = []
    for parca in ('kokam', 'otuzt', 'a123', 'rpcwby'):
        W = PC.W_kur(parca, pd.read_csv(os.path.join(girdi, PC.DOSYA[parca]), low_memory=False))[0]
        Wt = PC.tabanla(PC.disla(W)[0], 'B1')[['hucre', 'birim', 'kontrol_sira', 'u', 'L']]
        B = PC.BIRIMLER[parca]
        sL = M.O.gurultu({h: g.L.values for h, g in Wt.groupby('hucre')})[0]
        q = AKT[(AKT.parca == parca) & (AKT.dilim == 'birincil') & (AKT.haric.fillna('') == '')].iloc[0]
        akt = AK.aktarim_sozluk(AKT, parca, 'birincil')
        egri = lambda u: q.a * u + q.b * u ** 2
        dogru = lambda u: q.beta_sig * u
        for ad, f, het, sH in (('claim', egri, 0.0, sL), ('linear', dogru, 0.0, sL), ('heterogeneous', dogru, HETEROJEN, sL),
                               ('claim, sigma_H = 2 sigma_L', egri, 0.0, 2 * sL)):
            R = []
            for _ in range(N):
                S, Zt = cekim(Wt, f, sL, sH, rng, akt, het, B)
                R.append(karar_ozet(S, Zt, B))
            R = pd.DataFrame(R)
            d = dict(parca=parca, scenario=ad, N=N)
            for c in ('I1', 'I2', 'I3', 'I5', 'Z2'):
                h = R[c].map(lambda x: str(x).split(' ')[0])
                d['P_%s' % c] = 'sinanamaz' if (h == 'sinanamaz').all() else round(float((h == ('desteklenir' if c == 'Z2' else M.KARSILANDI)).mean()), 3)
            for c in ('E_sig', 'E_derin'):
                x = R[c].replace([np.inf, -np.inf], np.nan).dropna()
                if len(x):
                    d.update({c + '_median': float(np.median(x)), c + '_p10': float(np.percentile(x, 10)), c + '_p90': float(np.percentile(x, 90))})
            rows.append(d)
        print(parca, 'done', flush=True)
    pd.DataFrame(rows).to_csv(cikti, index=False)


if __name__ == '__main__':
    main()
