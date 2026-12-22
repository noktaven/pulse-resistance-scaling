"""30T set: primary case against the same-direction case on the same pairs (article, section S8 and table S10c).

Usage: python common_pairs.py <output folder>
Suffix _b: primary case (1C discharge to 6C charge); _a: same-direction case (0.5C charge to 6C charge). The band is assigned
A: from u of the primary case; B: only pairs in the same band in both cases; C: from u of the same-direction case.
"""
import os
import sys

import numpy as np
import pandas as pd

KOK = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(KOK, 'code'))
import cases as PC
import rules as M

SUTUN = ['hucre', 'birim', 'kontrol', 'kontrol_sira', 'sira_soc', 'soc', 'L', 'L0', 'IL', 'H', 'H0', 'IH', 'u', 'tahmin', 'cozuldu', 'e', 'bant', 'dV_mV']


def dilim_kos(D, ad):
    """Predictions of the main rule for one case."""
    dil = PC.dilim_al('otuzt', ad)
    W, _, _ = PC.W_kur('otuzt', D, dil)
    S, _ = M.birim_disi(PC.tabanla(PC.disla(W)[0], 'B1'), modeller=['T1-sig'])
    return S[SUTUN]


def ozet(x, son):
    return M.ozet(pd.DataFrame(dict(birim=x.birim, cozuldu=x['cozuldu' + son].astype(bool), e=x['e' + son], dV_mV=x['dV_mV' + son])))


def main():
    cikti = sys.argv[1]
    os.makedirs(cikti, exist_ok=True)
    D = pd.read_csv(os.path.join(KOK, 'tables', 'pulses', PC.DOSYA['otuzt']), low_memory=False)
    O = dilim_kos(D, 'birincil').merge(dilim_kos(D, 'L_0.5C_sarj'), on=['hucre', 'birim', 'kontrol'], suffixes=('_b', '_a'))
    assert ((O.sira_soc_b == O.sira_soc_a) & (O.H_b == O.H_a) & (O.H0_b == O.H0_a)).all()      # same high-current pulses
    O['bant_A'], O['bant_C'] = O.bant_b, O.bant_a
    O['bant_B'] = np.where(O.bant_b == O.bant_a, O.bant_b, 'farkli')
    OZ, GR = [], []
    for tanim in 'ABC':
        b = O['bant_' + tanim]
        for ad, son in (('birincil', '_b'), ('L_0.5C_sarj', '_a')):
            for bnt in ('sig', 'orta', 'derin'):
                o = ozet(O[b == bnt], son)
                OZ.append(dict(tanim=tanim, dilim=ad, bant=bnt, n=o['n'], n_birim=o['n_birim'], E=o['E'], s=o['s'], pay_asim=o['pay_asim']))
            for g in PC.BIRIMLER['otuzt']:
                s, d = (O[(O.birim == g) & (b == x)]['e' + son] for x in ('sig', 'derin'))
                m_g = float(np.median(d)); d_g = float(np.median(np.abs(d)) - np.median(np.abs(s)))
                GR.append(dict(tanim=tanim, dilim=ad, birim=g, n_sig=len(s), n_derin=len(d), m_g=m_g, d_g=d_g, kosul=bool(m_g > M.ESIK and d_g > 0)))
    O.to_csv(os.path.join(cikti, 'pairs.csv'), index=False)
    pd.DataFrame(OZ).to_csv(os.path.join(cikti, 'bands.csv'), index=False)
    pd.DataFrame(GR).to_csv(os.path.join(cikti, 'groups.csv'), index=False)


if __name__ == '__main__':
    main()
