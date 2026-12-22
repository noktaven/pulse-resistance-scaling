"""Datasets, cases and pairing of low- and high-current resistances (article, sections 2.2, 2.3, S3 and S6).

W_kur() returns one row per cell and check-up: L, H (ohm), IL (measured low current), IH (programmed high current).
"""
import numpy as np
import pandas as pd
import bv as O

T_KOKAM = 293.15
T_DIGER = 298.15
T_SOP10 = 283.15

BIRIMLER = {
    'kokam': ['Pack_1_06_20', 'Pack_2_08_19', 'Pack_3_09_03', 'Pack_4_04_17', 'Pack_5_05_11', 'Pack_6_07_02'],
    'a123': ['95k', '206k', '300k'],
    'otuzt': ['BCNP', 'BCNP1s', 'BCR', 'BOOST', 'CC'],
    'rpcwby': ['T1', 'T2'],
}

BIRINCIL = {
    'kokam':  dict(L=('bosalma', 5.0), H=('bosalma', 15.0), soc=('anma', 50.0), sure='10', taban='V0',
                   FZ=[('bosalma', 1.0), ('bosalma', 5.0), ('bosalma', 15.0)], TK=T_KOKAM),
    'a123':   dict(L=('bosalma', 2.5), H=('bosalma', 12.5), soc=('kesir', 50.0), sure='10', taban='V0',
                   FZ=[('bosalma', 2.5), ('bosalma', 12.5), ('bosalma', 25.0), ('bosalma', 37.5)], TK=T_DIGER),
    'otuzt':  dict(L=('bosalma', 1.0), H=('sarj', 6.0), soc=('nom', 20.0), sure='10', taban='V0',
                   FZ=[('bosalma', 1.0), ('sarj', 2.0), ('sarj', 6.0), ('sarj', 10.0)], TK=T_DIGER),
    'rpcwby': dict(L=('R_off', 3.0), H=('sarj', 15.0), soc=('nom', 50.0), sure='1', taban='V0', kesit='SOP25',
                   FZ=[('R_off', 3.0), ('sarj', 15.0)], TK=T_DIGER),
}
DOSYA = {'kokam': 'kokam_darbeler.csv', 'a123': 'a123_darbeler.csv', 'otuzt': 'otuzt_sarj_darbeler.csv',
         'rpcwby': 'rpcwby_darbeler.csv'}
AKIM_KOLU = {'kokam': 'I_nom_A', 'a123': 'I_nom_A', 'otuzt': 'C_orani', 'rpcwby': 'I_nom_A'}


def ikincil_dilimler(parca):
    """Secondary cases of a dataset."""
    b = BIRINCIL[parca]
    out = [('1s' if b['sure'] == '10' else '10s', dict(b, sure='1' if b['sure'] == '10' else '10')),
           ('egim', dict(b, taban='egim')), ('T_iki', dict(b, T_kural='iki')), ('rampasiz', dict(b, rampasiz=True))]
    if parca == 'kokam':
        out.append(('L_0.2C', dict(b, L=('bosalma', 1.0))))
        for s in (20.0, 30.0, 40.0, 60.0, 70.0, 80.0):
            out.append(('soc%d' % s, dict(b, soc=('anma', s))))
        out.append(('sarj_3C', dict(b, L=('sarj', 5.0), H=('sarj', 15.0), FZ=[('sarj', 1.0), ('sarj', 5.0), ('sarj', 15.0)])))
        out.append(('ikinci_akim', dict(b, L=('bosalma', 1.0), M=('bosalma', 5.0))))
    if parca == 'a123':
        out.append(('H_10C_1s', dict(b, H=('bosalma', 25.0), sure='1')))
        for s in (30.0, 45.0, 55.0, 70.0):
            out.append(('soc%d' % s, dict(b, soc=('kesir', s))))
        out.append(('soc_tol5', dict(b, soc_tol=5.0)))
    if parca == 'otuzt':
        out.append(('L_0.5C_sarj', dict(b, L=('sarj', 0.5), FZ=[('sarj', 0.5), ('sarj', 2.0), ('sarj', 6.0), ('sarj', 10.0)])))
        out.append(('L_0.5C_sarj_egim', dict(b, L=('sarj', 0.5), taban='egim', FZ=[('sarj', 0.5), ('sarj', 2.0), ('sarj', 6.0), ('sarj', 10.0)])))
        for s in (50.0, 5.0, 10.0, 15.0, 30.0, 40.0):
            out.append(('soc%d' % s, dict(b, soc=('nom', s))))
        out.append(('H_10C_soc20', dict(b, H=('sarj', 10.0))))
        out.append(('BCNP1s_haric', dict(b, haric=['BCNP1s'])))
        out.append(('ikinci_akim', dict(b, L=('sarj', 0.5), M=('sarj', 2.0),
                                        FZ=[('sarj', 0.5), ('sarj', 2.0), ('sarj', 6.0), ('sarj', 10.0)])))
    if parca == 'rpcwby':
        out.append(('SOP10', dict(b, kesit='SOP10', TK=T_SOP10)))
        for s in (20.0, 30.0, 40.0, 60.0):
            out.append(('soc%d' % s, dict(b, soc=('nom', s))))
    return out


def dilim_al(parca, ad):
    if ad == 'birincil':
        return BIRINCIL[parca]
    return dict(ikincil_dilimler(parca))[ad]


def _sec(D, parca, yon_akim):
    yon, akim = yon_akim
    k = AKIM_KOLU[parca] if AKIM_KOLU[parca] in D else 'I_istek_A'
    tur = D['tur'].fillna('darbe') if 'tur' in D else pd.Series('darbe', index=D.index)
    m = (tur == 'R_off') if yon == 'R_off' else ((D.yon == yon) & (tur != 'R_off'))
    return D[m & np.isclose(D[k].abs(), akim, rtol=0.02, atol=0.02)]


def _soc_anahtar(D, soc):
    tur, _ = soc
    if tur == 'anma':
        return 100 * (1 - D.Ah_bos / 5.0)
    if tur == 'kesir':
        return 100 * D.soc_kesir
    return D.soc_nom


def _kol(D, ad, yedek=None):
    if ad in D:
        return D[ad]
    if yedek is not None and yedek in D:
        return D[yedek]
    return pd.Series(np.nan, index=D.index)


def _payda(D, s):
    """Measured low current: the interrupted current for the recovery resistance, |I_pl - I_pre| otherwise."""
    if 'I_pl_%ss' % s in D:
        ip = D['I_pl_%ss' % s].astype(float); pre = _kol(D, 'I_pre_A').astype(float).fillna(0.0)
        out = (ip - pre).abs()
        pa = _kol(D, 'payda_A').astype(float)
        return out.where(~np.isfinite(pa), pa.abs())
    return D.I_med_A.abs()


def _tam(D, s):
    for c in ('tam_%ss' % s, 'tam_1s' if s == '1' else 'tam'):
        if c in D:
            return D[c].fillna(0).astype(int)
    return ((D.sure_s >= float(s) - 0.2) & D.akim_korunmus.fillna(0).astype(bool)).astype(int)


def W_kur(parca, D, dilim=None):
    """Pairs for one case, and the fresh multi-current resistances of each cell."""
    b = dilim or BIRINCIL[parca]
    D = D.copy()
    if 'kesit' in b and 'kesit' in D:
        D = D[D.kesit == b['kesit']]
    if b.get('haric'):
        D = D[~D.birim.isin(b['haric'])]
    D['_soc'] = _soc_anahtar(D, b['soc'])
    s = str(b['sure'])
    Rk = 'R_%ss_%s' % (s, b['taban'])
    tol = b.get('soc_tol', 15.0 if b['soc'][0] == 'kesir' else 5.0)
    L = _sec(D, parca, b['L']).copy()
    L['_d'] = (L._soc - b['soc'][1]).abs()
    L = L[L._d <= tol].sort_values(['hucre', 'kontrol', '_d', 'sira_soc'], kind='mergesort').groupby(['hucre', 'kontrol']).head(1)
    anahtar = ['hucre', 'kontrol', 'sira_soc']
    L = L.assign(_IL=_payda(L, s), _L1=(L['R_1s_%s' % b['taban']] if (s == '10' and 'R_1s_%s' % b['taban'] in L) else np.nan),
                 _Lsira=_kol(L, 'darbe_sira'), _Lonc=_kol(L, 'onceki_adim_I'), _Ldin=_kol(L, 'dinlenme_once_s'))
    W = L[['parca', 'hucre', 'birim', 'kontrol', 'kontrol_sira', 'sira_soc', '_soc', '_d', Rk, '_IL', '_L1', 'T_on', 'kap_Ah',
           '_Lsira', '_Lonc', '_Ldin']].rename(
        columns={Rk: 'L', '_IL': 'IL', '_L1': 'L1', 'T_on': 'T_on_L', '_soc': 'soc', '_d': 'soc_uzaklik', 'kap_Ah': 'kap',
                 '_Lsira': 'darbe_sira_L', '_Lonc': 'onceki_I_L', '_Ldin': 'dinlenme_L_s'})
    H = _sec(D, parca, b['H']).copy()
    ist = _kol(H, 'I_istek_A').astype(float)
    H = H.assign(_IH=ist.abs().where(np.isfinite(ist), H.I_nom_A.abs() if 'I_nom_A' in H else np.nan),
                 _IHo=(_kol(H, 'I_pl_%ss' % s).astype(float) - _kol(H, 'I_pre_A').astype(float).fillna(0.0)).abs(),
                 _tam=_tam(H, s), _bay=_kol(H, 'bayrak_%ss' % s), _kur=_kol(H, 'kural_%ss' % s), _ram=_kol(H, 'rampa_%ss' % s, 'rampa'),
                 _Hsira=_kol(H, 'darbe_sira'), _Honc=_kol(H, 'onceki_adim_I'), _Hdin=_kol(H, 'dinlenme_once_s'), _AhH=_kol(H, 'Ah_bos'))
    zs = [c for c in ('t0_s', 'tt0', 'darbe_sira') if c in H]
    H = H.sort_values(anahtar + zs, kind='mergesort').drop_duplicates(anahtar, keep='first')
    W = W.merge(H[anahtar + [Rk, '_IH', '_IHo', '_tam', '_bay', '_kur', '_ram', 'sure_s', 'T_on', '_Hsira', '_Honc', '_Hdin', '_AhH']].rename(
        columns={Rk: 'H', '_IH': 'IH', '_IHo': 'IH_olc', '_tam': 'H_tam', '_bay': 'H_bayrak', '_kur': 'H_kural', '_ram': 'H_rampa',
                 'sure_s': 'H_sure', 'T_on': 'T_on_H', '_Hsira': 'darbe_sira_H', '_Honc': 'onceki_I_H', '_Hdin': 'dinlenme_H_s',
                 '_AhH': 'Ah_bos_H'}), on=anahtar, how='left')
    W['H_var'] = W.IH.notna()
    if 'M' in b:
        M = _sec(D, parca, b['M']).copy()
        M = M.assign(_IM=_payda(M, s), _Mtam=_tam(M, s))
        M = M.sort_values(anahtar + [c for c in ('t0_s', 'tt0', 'darbe_sira') if c in M], kind='mergesort').drop_duplicates(anahtar, keep='first')
        W = W.merge(M[anahtar + [Rk, '_IM', '_Mtam']].rename(columns={Rk: 'M', '_IM': 'IM', '_Mtam': 'M_tam'}), on=anahtar, how='left')
        W['M'] = W.M / 1000.0
    W['L'] = W.L / 1000.0; W['H'] = W.H / 1000.0; W['L1'] = W.L1 / 1000.0
    W['C_guncel'] = W.IH / W.kap
    W['vL'] = float(O.vt2(b['TK'])); W['vH'] = float(O.vt2(b['TK']))
    FZn, FZn2 = {}, {}
    sira = W.sort_values('kontrol_sira').groupby('hucre')
    for h, g in sira:
        nokta = []
        for _, r in g.head(2).iterrows():
            I, R = [], []
            for ya in b['FZ']:
                x = _sec(D, parca, ya)
                x = x[(x.hucre == r.hucre) & (x.kontrol == r.kontrol) & (x.sira_soc == r.sira_soc)]
                if len(x):
                    I.append(float(_payda(x, s).iloc[0]))
                    R.append(float(x[Rk].iloc[0]) / 1000.0 if (int(_tam(x, s).iloc[0]) == 1 or tuple(ya) == tuple(b['L'])) else np.nan)
                else:
                    I.append(np.nan); R.append(np.nan)
            nokta.append((np.array(I, float), np.array(R, float)))
        FZn[h] = nokta[0]
        if len(nokta) == 2:
            I2 = np.exp(0.5 * (np.log(nokta[0][0]) + np.log(nokta[1][0])))
            R2 = np.exp(0.5 * (np.log(nokta[0][1]) + np.log(nokta[1][1])))
            FZn2[h] = (I2, R2)
    return W.sort_values(['hucre', 'kontrol_sira']).reset_index(drop=True), FZn, FZn2


def disla(W, T_tol=3.0, T_kural='L'):
    """Excludes incomplete pairs and pairs whose starting temperature deviates by more than 3 K from the first check-up."""
    W = W.copy()
    W['neden'] = ''
    W.loc[~np.isfinite(W.L), 'neden'] += 'L_yok;'
    W.loc[~W.H_var.astype(bool), 'neden'] += 'H_yok;'
    W.loc[W.H_var.astype(bool) & (W.H_tam.fillna(0) != 1), 'neden'] += 'H_tam_degil;'
    ilk = W.sort_values('kontrol_sira').groupby('hucre')
    for kol, ad in (('T_on_L', 'T_sapma_L;'), ('T_on_H', 'T_sapma_H;')):
        if kol == 'T_on_H' and T_kural != 'iki':
            continue
        T0m = pd.to_numeric(W.hucre.map(ilk[kol].first()), errors='coerce').astype(float)
        dT = (pd.to_numeric(W[kol], errors='coerce').astype(float) - T0m).abs()
        W.loc[np.isfinite(dT) & (dT > T_tol) & T0m.between(0, 60), 'neden'] += ad
    ilk = W.sort_values('kontrol_sira').groupby('hucre').head(1)
    kotu = ilk[ilk.neden != ''].hucre
    W.loc[W.hucre.isin(kotu), 'neden'] += 'taban_yok;'
    return W[W.neden == ''].drop(columns='neden').reset_index(drop=True), W[W.neden != ''].reset_index(drop=True)


def tabanla(W, taban='B1'):
    """Fresh values: B1 first check-up, B2 geometric mean of the first two. Adds u and v."""
    W = W.sort_values(['hucre', 'kontrol_sira']).reset_index(drop=True).copy()
    W['sira_h'] = W.groupby('hucre').cumcount()
    k = 1 if taban == 'B1' else 2
    say = W.groupby('hucre').sira_h.transform('max') + 1
    W = W[say >= k].copy()
    W['ref'] = W.sira_h < k
    for c in [c for c in ('L', 'H', 'kap', 'L1', 'M') if c in W]:
        r = W[W.ref].groupby('hucre')[c].apply(lambda x: float(np.exp(np.mean(np.log(x)))) if np.all(x > 0) else np.nan)
        W[c + ('_0' if c == 'L1' else '0')] = W.hucre.map(r)
    W['u'] = np.log(W.L / W.L0)
    W['v'] = np.log(W.H / W.H0)
    W['son'] = W.sira_h == W.groupby('hucre').sira_h.transform('max')
    return W.reset_index(drop=True)


def ozel_suzgec(Wt, dil):
    """Case without ramped pulses."""
    if dil.get('rampasiz') and 'H_rampa' in Wt:
        Wt = Wt[Wt.ref | (Wt.H_rampa.fillna(0).astype(float) != 1)].reset_index(drop=True)
    return Wt


def eslesme_sayimi(D, dilim, W, Wp, X):
    """Number of check-ups, complete and incomplete pulses, exclusions and eligible pairs."""
    Dk = D[D.kesit == dilim['kesit']] if ('kesit' in dilim and 'kesit' in D) else D
    bay = W.H_bayrak.fillna('').astype(str)
    kirp = W.H_var & (W.H_tam.fillna(0) != 1)
    return dict(planlanan_kontrol=Dk.groupby(['hucre', 'kontrol']).ngroups, L_bulunan=len(W), L_gecerli=int(np.isfinite(W.L).sum()),
                H_bulunan=int(W.H_var.sum()), H_tam=int((W.H_tam == 1).sum()), H_kirpilan=int(kirp.sum()),
                kirpilan_sure=int((kirp & bay.str.contains('sure_yetersiz')).sum()),
                kirpilan_akim=int((kirp & bay.str.contains('akim_sinirli|akim_sapmasi|yon_hatali')).sum()),
                zamanlama_bozuk=int((kirp & bay.str.contains('veri_boslugu|plato_az_ornek')).sum()),
                H_rampa=int((W.H_rampa.fillna(0) == 1).sum()),
                sicaklik_dusen=int(X.neden.str.contains('T_sapma').sum()) if len(X) else 0,
                taban_yok_dusen=int(X.neden.str.contains('taban_yok').sum()) if len(X) else 0, uygun_satir=len(Wp))
