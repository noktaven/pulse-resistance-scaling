"""Tables selected from the output of evaluate.py for the article and the figures.

Usage: python summary_tables.py <folder with the result tables> <output folder>
"""
import os
import sys

import numpy as np
import pandas as pd


def main():
    B, T = sys.argv[1:3]
    os.makedirs(T, exist_ok=True)
    oku = lambda ad: pd.read_csv(os.path.join(B, ad), low_memory=False)
    yaz = lambda d, ad: d.round(4).to_csv(os.path.join(T, ad), index=False)

    # all rules in one band, ordered by E
    K = oku('karsilastirma.csv')
    for parca, set_ad in (('kokam', 'kokam'), ('otuzt', '30T'), ('a123', 'a123'), ('rpcwby', 'second_30T')):
        for bant, bant_ad in (('sig', 'shallow'), ('orta', 'middle'), ('derin', 'deep')):
            x = K[(K.parca == parca) & (K.bant == bant)].drop(columns=['parca', 'birim_fark'])
            yaz(x.sort_values('E'), 'rules_%s_%s.csv' % (set_ad, bant_ad))

    # 30T groups: shallow- and deep-band error of power-law scaling
    S = oku('S_otuzt.csv')
    n = S[S.model == 'T1-sig'].groupby(['birim', 'bant']).size().unstack(fill_value=0)
    I1 = oku('birim_I1.csv')
    mE = I1[(I1.parca == 'otuzt') & (I1.model == 'T1-sig')].set_index('birim').mE
    G = oku('grup_I2.csv')
    G = G[G.parca == 'otuzt']
    yaz(pd.DataFrame(dict(birim=G.birim, n_sig=G.birim.map(n.sig), n_derin=G.birim.map(n.derin), mE_sig=G.birim.map(mE), m_g=G.m_g, d_g=G.d_g)),
        'groups_30T.csv')

    # sustained exceedance: error at the onset and at the last check-up
    H = oku('gecis_hucre.csv')
    rows = []
    for parca, h in H.groupby('parca', sort=False):
        x = oku('S_%s.csv' % parca)
        x = x[x.model == 'T1-sig'].sort_values(['hucre', 'kontrol_sira'])
        x['hucre'] = x.hucre.astype(str)
        for r in h.itertuples():
            g = x[x.hucre == str(r.hucre)]
            d = dict(parca=parca, hucre=r.hucre, birim=r.birim, sinif=r.sinif, baslangic_kontrol=r.baslangic_kontrol, e_baslangic=np.nan,
                     kap_orani_baslangic=np.nan, son_kontrol=int(g.kontrol_sira.iloc[-1]), e_son=float(g.e.iloc[-1]), u_son=float(g.u.iloc[-1]))
            if pd.notna(r.baslangic_kontrol):
                b = g[g.kontrol_sira == r.baslangic_kontrol].iloc[0]
                d['e_baslangic'] = float(b.e)
                if parca in ('a123', 'rpcwby'):      # sets with an independent capacity measurement
                    d['kap_orani_baslangic'] = float(b.kap / b.kap0)
            rows.append(d)
    yaz(pd.DataFrame(rows), 'sustained_exceedance.csv')

    # number of 30T pairs for which the same-ampere resistance can be interpolated
    A = oku('sabit_amper_otuzt.csv')
    A['bant'] = pd.cut(A.u, [-np.inf, 0.2, 0.6, 0.8, np.inf], right=False, labels=['u < 0.2', 'sig', 'orta', 'derin'])
    A['n_ara_deger'] = A.destek != 'yok'
    yaz(A.groupby(['birim', 'bant'], observed=True).n_ara_deger.agg(['sum', 'size']).rename(columns={'sum': 'n_ara_deger', 'size': 'n'}).reset_index(),
        'same_ampere_coverage.csv')


if __name__ == '__main__':
    main()
