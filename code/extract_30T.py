"""30T set: pulse table (discharge and charge pulses) from the HPPC .mat files (80 in the main calculation, 287 in the dataset).

Usage: python extract_30T.py <folder with hppc-cc, hppc-cc2, hppc-boost, hppc-bcnp, hppc-bcnp1s, hppc-bcr> <output.csv>
The 1C current of the programme is not stored in the files; it is taken as the median plateau current of the 1C discharge pulses.
"""
import sys
import os
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.io as sio
from extract_30T_common import NAN, egim_tabani, darbe_tau, darbe_ozeti, kosular, T_once

KLASOR = [('hppc-cc', 'CC', 'CC'), ('hppc-cc2', 'CC2', 'CC'), ('hppc-boost', 'BOOST', 'BOOST'),
          ('hppc-bcnp', 'BCNP', 'BCNP'), ('hppc-bcnp1s', 'BCNP1s', 'BCNP1s'), ('hppc-bcr', 'BCR', 'BCR')]
SOC_SIRA = [100, 95, 90, 80, 70, 60, 50, 40, 30, 20, 15, 10, 5]
DUZ_B = [1.0, 4.0, 8.0, 11.5]
DUZ_S = [0.5, 2.0, 6.0, 10.0]
SIFIR = 0.02
C_NOM = 3.0
SURE_ALT, SURE_UST = 0.3, 11.0


def dosyalari_bul(veri):
    out = []
    for kl, hucre, grup in KLASOR:
        yol = os.path.join(veri, kl)
        if not os.path.isdir(yol):
            continue
        adlar = sorted([f for f in os.listdir(yol) if f.endswith('.mat')], key=lambda f: int(re.search(r'#(\d+)', f).group(1)))
        for ks, f in enumerate(adlar):
            out.append((os.path.join(yol, f), hucre, grup, ks + 1))
    return out


def isle(yol, hucre, grup, ks):
    """One table row per pulse of a file."""
    ad = os.path.basename(yol)
    cyc = int(re.search(r'#(\d+)', ad).group(1))
    m = sio.loadmat(yol, squeeze_me=True, struct_as_record=False)['meas']
    t = np.asarray(m.Time, float)
    I = np.asarray(m.Current, float)
    Ah = np.asarray(m.Ah, float)
    T = np.asarray(m.Battery_temp_DegC, float)
    V = np.array(m.Voltage, float)
    sifirdisi = np.abs(I) >= SIFIR
    dt = np.diff(t)
    ad_ = []
    for isaret, yon in ((-1, 'bosalma'), (1, 'sarj')):
        for a, b in kosular(sifirdisi & (np.sign(I) == isaret)):
            if b > a and SURE_ALT <= t[b] - t[a] <= SURE_UST and float(np.median(dt[a:b])) < 0.2:
                ad_.append((a, b, yon))
    ad_.sort()
    sayac = {'bosalma': 0, 'sarj': 0}
    D = []
    for a, b, yon in ad_:
        v0 = a - 1
        while v0 >= 0 and abs(I[v0]) >= SIFIR:
            v0 -= 1
        r0 = v0
        while r0 - 1 >= 0 and abs(I[r0 - 1]) < SIFIR:
            r0 -= 1
        k = sayac[yon]
        sayac[yon] += 1
        blok = k // 4 + 1
        duz = (DUZ_B if yon == 'bosalma' else DUZ_S)[k % 4]
        j = r0 - 1
        if j >= 0:
            jb = j
            while jb - 1 >= 0 and abs(I[jb - 1]) >= SIFIR and np.sign(I[jb - 1]) == np.sign(I[j]):
                jb -= 1
            onceki_I = float(np.median(I[jb:j + 1])); onceki_sure = float(t[j] - t[jb])
        else:
            onceki_I = NAN; onceki_sure = NAN
        D.append(dict(a=a, b=b, v0=v0, r0=r0, yon=yon, k=k, blok=blok, duz=duz, onceki_I=onceki_I, onceki_sure=onceki_sure))
    for bl in set(d['blok'] for d in D):
        for i, d in enumerate(sorted([d for d in D if d['blok'] == bl], key=lambda x: x['a'])):
            d['darbe_sira'] = i + 1
    pl = []
    for d in D:
        if d['yon'] == 'bosalma' and d['duz'] == 1.0:
            tp = t[d['a']:d['b'] + 1] - t[d['v0']]
            Ia = np.abs(I[d['a']:d['b'] + 1])
            pl.append(float(np.median(Ia[tp >= 0.5])) if (tp >= 0.5).any() else NAN)
    I1C = float(np.nanmedian(pl)) if pl else NAN
    kap = float(-np.min(Ah))
    S = []
    for d in D:
        a, b, v0, r0 = d['a'], d['b'], d['v0'], d['r0']
        din_s = float(t[v0] - t[r0])
        Ton, Tg = T_once(t, T, v0, r0)
        isaret = 1.0 if d['yon'] == 'bosalma' else -1.0
        I_istek = -isaret * d['duz'] * I1C
        soc_nom = SOC_SIRA[d['blok'] - 1] if d['blok'] <= 13 else -1
        soc_kesir = float(1.0 + Ah[v0] / kap)
        rec = dict(parca='30T_sarj', hucre=hucre, birim=grup, kontrol=cyc, kontrol_sira=ks, dosya=ad, kesit='hppc',
                   yon=d['yon'], tur='darbe', darbe_id=f'30T_{hucre}_{cyc}_{d["yon"][0]}{d["k"]:02d}',
                   C_orani=d['duz'], buyuk=int((d['yon'], d['duz']) not in (('bosalma', 1.0), ('sarj', 0.5))),
                   I_istek_A=I_istek, istek_kaynak='program_1C_geri_kestirim', I1C_A=I1C,
                   soc_nom=soc_nom, sira_soc=d['blok'], darbe_sira=d['darbe_sira'],
                   Ah_bos=float(-Ah[v0]), kap_Ah=kap, kap_kaynak='hppc_min_Ah', soc_kesir=soc_kesir,
                   soc_kayma=100.0 * soc_kesir - soc_nom, C_guncel=abs(I_istek) / kap, dinlenme_once_s=din_s,
                   onceki_adim_I=d['onceki_I'], onceki_adim_sure_s=d['onceki_sure'], T_on=Ton, T_gecersiz=Tg,
                   t_on_abs=float(t[v0]), t0_abs=float(t[a]))
        rec.update(darbe_ozeti(t, I, v0, a, b))
        rec['C_anma'] = rec['I_med_A'] / C_NOM
        eg, W, ne = egim_tabani(t, V, r0, v0, din_s)
        rec.update(egim_mV_s=1000.0 * eg if np.isfinite(eg) else NAN, egim_pencere_s=W, n_egim=ne)
        rec.update(darbe_tau(t, I, V, v0, a, b, I_istek, isaret, eg, True))
        S.append(rec)
    return S


SIRA = ['parca', 'hucre', 'birim', 'kontrol', 'kontrol_sira', 'dosya', 'kesit', 'yon', 'tur', 'darbe_id', 'buyuk',
        'C_orani', 'I_istek_A', 'I_pre_A', 'istek_kaynak', 'I1C_A', 'I_med_A', 'C_anma', 'C_guncel', 'sure_s',
        'n_ornek', 't_ilk_ornek', 'soc_nom', 'sira_soc', 'darbe_sira', 'Ah_bos', 'kap_Ah', 'kap_kaynak', 'soc_kesir', 'soc_kayma',
        'dinlenme_once_s', 'onceki_adim_I', 'onceki_adim_sure_s', 'T_on', 'T_gecersiz', 't90',
        'tam_1s', 'kural_1s', 'bayrak_1s', 'zaman_1s', 'I_pl_1s', 'rampa_1s', 't_deger_1s',
        'tam_10s', 'kural_10s', 'bayrak_10s', 'zaman_10s', 'I_pl_10s', 'rampa_10s', 't_deger_10s',
        'R_1s_V0', 'R_10s_V0', 'R_1s_egim', 'R_10s_egim', 't_1s', 't_10s', 'egim_mV_s', 'egim_pencere_s', 'n_egim',
        't_on_abs', 't0_abs']


def main():
    veri, cikti = sys.argv[1:3]
    S = []
    for yol, hucre, grup, ks in dosyalari_bul(veri):
        S += isle(yol, hucre, grup, ks)
    D = pd.DataFrame(S)[SIRA]
    D.to_csv(cikti, index=False)
    print(len(D), 'rows')


if __name__ == '__main__':
    main()
