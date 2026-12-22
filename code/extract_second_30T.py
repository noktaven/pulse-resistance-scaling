"""Second 30T set: pulse table from the Arbin *_Wb_1.CSV files (two cells, 1 s sampling).

Usage: python extract_second_30T.py <folder with test1/1_Test#1 and test2/2_Test#2> <output.csv>
One row per high-current pulse and one row per recovery ("R_off", the low-current measurement).
"""
import sys
import os
import re
import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from extract_30T_common import NAN, egim_tabani, darbe_tau, R_off_tau, darbe_ozeti, T_once

HUCRE = {'test1': ('T3', 'T38', 'T1'), 'test2': ('T19', 'T40', 'T2')}
IZIN = ('Test_Time', 'Step_Time', 'Cycle_Index', 'Step_Index', 'Current', 'Voltage',
        'Charge_Capacity', 'Discharge_Capacity', 'Aux_Temperature_')
AD = dict(Test_Time='tt', Step_Time='st', Cycle_Index='cyc', Step_Index='step', Current='I', Voltage='V',
          Charge_Capacity='Qc', Discharge_Capacity='Qd')
YASAK = ('Power', 'MV_UD', 'ACR', 'Internal', 'Energy', 'dV/dt', 'dQ/dV', 'dV/dQ')
NOM = [100, 95, 90, 80, 70, 60, 50, 40, 30, 20, 15, 10, 5, 2, 0.5]
BUYUK_A = 4.0
DIN = 0.01
KUCUK_PROGRAM = (-3.0, -1.0, -0.5)
DIZI = {}


def oku(yol):
    """Time, current, voltage, charge and temperature columns of a file."""
    bas = pd.read_csv(yol, nrows=0, encoding='latin-1').columns
    es = {}
    for c in bas:
        s = c.replace('\ufeff', '').strip()
        for k in IZIN:
            if s.startswith(k) and not any(x in s for x in YASAK) and 'dT/dt' not in s:
                es[c] = AD[k] if k in AD else 'T' + s.split('_')[2].split('(')[0]
    return pd.read_csv(yol, usecols=list(es), encoding='latin-1', low_memory=False).rename(columns=es)


def kucuk_istek(Imed):
    for v in KUCUK_PROGRAM:
        if abs(Imed - v) <= 0.05 * abs(v):
            return v
    return NAN


def isle(yol, test):
    """Rows for the pulses and recoveries of one file, and the capacity steps in it."""
    ad = os.path.basename(yol)
    tur_d = 'Charac' if 'charac' in ad.lower() else 'aging'
    cyc_ad = int(re.search(r'Cycle(\d+)', ad).group(1))
    df = oku(yol)
    Th, To, TN = HUCRE[test]
    st = df.st.to_numpy(float); step = df.step.to_numpy(int); cyc = df.cyc.to_numpy(int)
    tt = df.tt.to_numpy(float); I = df.I.to_numpy(float); V = df.V.to_numpy(float).copy()
    Qd = df.Qd.to_numpy(float); Qc = df.Qc.to_numpy(float)
    TH = df[Th].to_numpy(float) if Th in df else np.full(len(df), np.nan)
    del df
    n = len(I)
    absI = np.abs(I)
    yeni = np.r_[True, (step[1:] != step[:-1]) | (cyc[1:] != cyc[:-1]) | (st[1:] < st[:-1] - 1e-6)]
    b = np.flatnonzero(yeni); e = np.r_[b[1:], n]
    K = []
    for a, z in zip(b, e):
        Ia = I[a:z]
        mx = float(absI[a:z].max())
        k = dict(a=int(a), z=int(z), n=int(z - a), sure=float(st[z - 1]), Imed=float(np.median(Ia)), I0=float(Ia[0]),
                 Ison=float(Ia[-1]), Imaxabs=mx, Iminabs=float(absI[a:z].min()), step=int(step[a]), din=bool(mx < DIN))
        if k['din']:
            k['tip'] = 'din'
        elif mx > BUYUK_A:
            if k['sure'] <= 12.0:
                k['tip'] = 'H_bos' if (k['I0'] < 0 or k['Imed'] < 0) else 'H_sarj'
            elif -19.0 < k['Imed'] < -17.0:
                k['tip'] = 'D18'
            else:
                k['tip'] = 'H_uzun'
        elif -3.1 < k['Imed'] < -0.4:
            k['tip'] = 'kucuk_bos'
        elif 0.4 < k['Imed'] <= 3.1:
            k['tip'] = 'kucuk_sarj'
        else:
            k['tip'] = 'diger'
        K.append(k)

    def geri(j):
        jj = j - 1; ilk = None; top = 0.0
        while jj >= 0:
            k = K[jj]
            if k['n'] <= 1:
                jj -= 1; continue
            if k['din']:
                ilk = jj; top += k['sure']; jj -= 1; continue
            break
        return ilk, top, jj

    net = Qd - Qc
    sif = np.r_[False, (Qd[1:] < Qd[:-1] - 1e-6) | (Qc[1:] < Qc[:-1] - 1e-6)]
    dnet = np.r_[net[0], np.diff(net)]
    dnet[sif] = net[sif]
    netc = np.cumsum(dnet)
    gecis = -1; kk = 0; sarj_netc = np.nan
    H, KAP = [], []
    for j, k in enumerate(K):
        a, z = k['a'], k['z']
        if (0.4 < k['I0'] <= 3.1 and k['Imaxabs'] <= 3.1 and k['Imed'] > 0.05 and k['sure'] > 60
                and abs(k['Ison']) <= 0.25 and abs(k['Ison']) < 0.5 * k['I0']):
            gecis += 1; kk = 0; sarj_netc = netc[z - 1]
        k['gecis'] = gecis; k['k_kucuk'] = kk
        k['dod'] = netc[a - 1] - sarj_netc if a > 0 else np.nan
        if tur_d == 'Charac' and k['tip'] == 'kucuk_bos' and k['n'] > 50 and abs(k['Imed'] + 3.0) < 0.05 and k['sure'] > 1500:
            KAP.append(dict(Q_Ah=Qd[z - 1] - (Qd[a - 1] if a > 0 else 0.0), tt0=tt[a], sure=k['sure']))
        if k['tip'] in ('H_bos', 'H_sarj') and k['n'] >= 2:
            H.append(j)
        if k['tip'] == 'kucuk_bos' and k['n'] >= 3:
            kk += 1
    P = []
    for j in H:
        k = K[j]
        a, z = k['a'], k['z']
        i_on = a - 1
        if i_on >= 0 and absI[i_on] < DIN:
            r0 = i_on
            while r0 - 1 >= 0 and absI[r0 - 1] < DIN:
                r0 -= 1
            t_din0 = tt[r0] - st[r0]
            din_s = float(tt[i_on] - t_din0)
        else:
            r0 = a; din_s = 0.0
        ilk, din_top, p = geri(j)
        onc = K[p] if p >= 0 else None
        d = dict(j=j, a=a, z=z, i_on=i_on, r0=r0, din_s=din_s, onc=onc, din_top=din_top)
        d['Roff'] = None
        if onc is not None and onc['tip'] == 'kucuk_bos' and onc['n'] >= 3 and din_s > 0:
            j_son = r0 - 1
            if j_son >= onc['a'] and I[j_son] < -0.4 and I[j_son] > -3.1:
                d['Roff'] = dict(j_bas=onc['a'], j_son=j_son, k0=r0, k1=i_on, adim_s=onc['sure'], I_adim=onc['Imed'])
        P.append(d)
    rows = []
    for d in P:
        k = K[d['j']]
        a, z, i_on, r0 = d['a'], d['z'], d['i_on'], d['r0']
        yon = 'bosalma' if k['tip'] == 'H_bos' else 'sarj'
        Iset = -30.0 if yon == 'bosalma' else 15.0
        onc = d['onc']
        did = f'RPC_{TN}_{cyc_ad}_{tur_d[0]}_{tt[a]:.0f}'
        Ton, Tg = T_once(tt, TH, i_on, r0) if d['din_s'] > 0 else (NAN, 0)
        base = dict(parca='RPCWBY', hucre=TN, birim=TN, dosya=ad, test=test, tur_d=tur_d, cyc_ad=cyc_ad,
                    T_nom=25 if tur_d == 'Charac' else 10, gecis=k['gecis'], k_kucuk=k['k_kucuk'], step=k['step'],
                    Ah_bos=float(k['dod']), tt0=float(tt[a]))
        rec = dict(base, yon=yon, tur='darbe', darbe_id=did, tip=k['tip'], buyuk=1, Iset_CCCV=Iset,
                   dinlenme_once_s=d['din_s'], din_top_s=d['din_top'],
                   onceki_tip=onc['tip'] if onc else '', onceki_adim_I=onc['Imed'] if onc else NAN,
                   onceki_adim_sure_s=onc['sure'] if onc else NAN,
                   T_on=Ton, T_gecersiz=Tg, t_on_abs=float(tt[i_on]) if i_on >= 0 else NAN, t_son_abs=float(tt[z - 1]))
        rec.update(darbe_ozeti(tt, I, i_on, a, z - 1))
        eg = NAN
        if d['din_s'] > 0:
            eg, W, ne = egim_tabani(tt, V, r0, i_on, d['din_s'])
            rec.update(egim_mV_s=1000.0 * eg if np.isfinite(eg) else NAN, egim_pencere_s=W, n_egim=ne)
        else:
            rec.update(egim_mV_s=NAN, egim_pencere_s=NAN, n_egim=0)
        idx = np.r_[max(i_on, 0), np.arange(a, z)]
        DIZI[did] = dict(t=tt[idx].copy(), I=I[idx].copy(), V=V[idx].copy(), egim=eg,
                         V_ok=d['din_s'] > 0, isaret=1.0 if yon == 'bosalma' else -1.0)
        R = d['Roff']
        rec['L_id'] = ''
        if R is not None:
            lid = did + '_Roff'
            rec['L_id'] = lid
            I_ist_yuk = kucuk_istek(R['I_adim'])
            Lr = dict(base, yon='bosalma', tur='R_off', darbe_id=lid, tip='R_off', buyuk=0, I_istek_A=I_ist_yuk,
                      istek_kaynak='program' if np.isfinite(I_ist_yuk) else 'istek_yok', I_med_A=abs(R['I_adim']),
                      sure_s=R['adim_s'], onceki_yuk_sure_s=R['adim_s'], onceki_yuk_sure_uygun=int(50.0 <= R['adim_s'] <= 200.0),
                      dinlenme_once_s=NAN, dinlenme_sonra_s=d['din_s'], onceki_tip='kucuk_bos', onceki_adim_I=R['I_adim'],
                      onceki_adim_sure_s=R['adim_s'], T_on=Ton, T_gecersiz=Tg, t_on_abs=float(tt[R['j_son']]),
                      t_yuk_son_abs=float(tt[R['j_son']]), eslesen_darbe_id=did)
            Lr.update(R_off_tau(tt, I, V, R['j_bas'], R['j_son'], R['k0'], R['k1'], I_ist_yuk, True))
            rows.append(Lr)
        rows.append(rec)
    return rows, KAP


def duzeyler(dosyalar):
    """Pairs each characterisation file with the ageing file that follows it; one pair is one check-up."""
    DZ = []
    for test in sorted(set(t for _, t in dosyalar)):
        ad = [os.path.basename(p) for p, t in dosyalar if t == test]
        ch = sorted(int(re.search(r'Cycle(\d+)', x).group(1)) for x in ad if 'charac' in x.lower())
        ag = sorted(int(re.search(r'Cycle(\d+)', x).group(1)) for x in ad if 'charac' not in x.lower())
        cift = []; kul = set()
        for a in ag:
            c = [c for c in ch if 3 <= a - c <= 25 and c not in kul]
            if c:
                cift.append((c[-1], a)); kul.add(c[-1])
            else:
                cift.append((np.nan, a))
        for c in ch:
            if c not in kul:
                cift.append((c, np.nan))
        cift.sort(key=lambda x: np.nanmin([x[0], x[1]]))
        for i, (c, a) in enumerate(cift):
            DZ.append(dict(test=test, duzey=i + 1, cyc_charac=c, cyc_aging=a))
    return pd.DataFrame(DZ)


TAU_SUT = ['tam_{}', 'kural_{}', 'bayrak_{}', 'zaman_{}', 'I_pl_{}', 'rampa_{}', 't_deger_{}']
SIRA = (['parca', 'hucre', 'birim', 'kontrol', 'kontrol_sira', 'dosya', 'kesit', 'akim_turu', 'yon', 'tur', 'darbe_id', 'buyuk',
         'L_id', 'eslesen_darbe_id', 'C_orani', 'I_istek_A', 'I_pre_A', 'istek_kaynak', 'I_med_A', 'C_anma',
         'C_guncel', 'sure_s', 'n_ornek', 't_ilk_ornek', 'soc_nom', 'sira_soc', 'darbe_sira', 'Ah_bos', 'kap_Ah', 'kap_kaynak',
         'soc_kesir', 'soc_kayma', 'soc_etiket', 'dinlenme_once_s', 'dinlenme_sonra_s', 'onceki_adim_I', 'onceki_adim_sure_s',
         'T_on', 'T_gecersiz', 't90']
        + [c.format('1s') for c in TAU_SUT] + [c.format('10s') for c in TAU_SUT]
        + ['R_1s_V0', 'R_10s_V0', 'R_1s_egim', 'R_10s_egim', 't_1s', 't_10s', 'egim_mV_s', 'egim_pencere_s', 'n_egim',
           'I_son_yuk_A', 'I_dinlenme_A', 'payda_A', 't_ilk_dinlenme_s', 'n_off_uyum', 'onceki_yuk_sure_s', 'onceki_yuk_sure_uygun',
           'onceki_15A_ara_s', 'tip', 'test', 'tur_d', 'cyc_ad', 'T_nom', 'gecis', 'ilk_gecis', 'k_kucuk', 'step', 'tt0',
           't_on_abs', 't_son_abs', 't_yuk_son_abs', 'C25', 'C_C0', 'din_top_s', 'onceki_tip'])


def sonra_isle(D, KP, DZ):
    """Adds check-up number, capacity, SOC and the 1 s and 10 s resistances."""
    cmap = {}
    for r in DZ.itertuples():
        if np.isfinite(r.cyc_charac):
            cmap[(r.test, 'Charac', int(r.cyc_charac))] = r.duzey
        if np.isfinite(r.cyc_aging):
            cmap[(r.test, 'aging', int(r.cyc_aging))] = r.duzey
    kap1 = KP.sort_values('tt0').groupby(['test', 'cyc_ad']).Q_Ah.first() if len(KP) else pd.Series(dtype=float)
    DZ['C25'] = [kap1.get((r.test, r.cyc_charac), np.nan) for r in DZ.itertuples()]
    DZ['C25_ara'] = 0
    for t in DZ.test.unique():
        g = DZ[DZ.test == t]
        x = np.where(g.cyc_charac.notna(), g.cyc_charac, g.cyc_aging).astype(float)
        ok = g.C25.notna().to_numpy()
        if (~ok).any() and ok.sum() >= 2:
            DZ.loc[g.index[~ok], 'C25'] = np.interp(x[~ok], x[ok], g.C25.to_numpy()[ok])
            DZ.loc[g.index[~ok], 'C25_ara'] = 1
    DZ['C_C0'] = DZ.C25 / DZ.groupby('test').C25.transform('first')
    DZi = DZ.set_index(['test', 'duzey'])
    D['kontrol'] = [cmap.get((a, b, c), np.nan) for a, b, c in zip(D.test, D.tur_d, D.cyc_ad)]
    D['kontrol_sira'] = D.kontrol
    D['C25'] = [DZi.C25.get((a, d), np.nan) for a, d in zip(D.test, D.kontrol)]
    D['C_C0'] = [DZi.C_C0.get((a, d), np.nan) for a, d in zip(D.test, D.kontrol)]
    D['kap_Ah'] = D.C25
    D['kap_kaynak'] = ['charac_-3A_adimi' if DZi.C25_ara.get((a, d), 1) == 0 else 'ara_deger' for a, d in zip(D.test, D.kontrol)]
    D['soc_kesir'] = 1.0 - D.Ah_bos / D.C25
    D['soc_nom'] = [min(NOM, key=lambda q: abs(q - 100 * s)) if np.isfinite(s) else np.nan for s in D.soc_kesir]
    D['sira_soc'] = D.k_kucuk
    D['soc_etiket'] = [NOM[int(k)] if 0 <= k < len(NOM) else np.nan for k in D.k_kucuk]
    D['C_orani'] = D.I_med_A / D.C25
    D['C_anma'] = D.I_med_A / 3.0
    H = D.tur == 'darbe'
    D['kesit'] = np.where(D.tur_d == 'Charac', 'SOP25', 'SOP10')
    mh = H & (D.tur_d == 'Charac') & (((D.tip == 'H_bos') & (D.din_top_s >= 3000)) |
                                       ((D.tip == 'H_sarj') & (D.onceki_tip == 'H_bos') & D.din_top_s.between(50, 70)))
    D.loc[mh, 'kesit'] = 'HPPC25'
    D['akim_turu'] = np.where(H, 'CP', 'kucuk')
    D.loc[mh, 'akim_turu'] = 'CCCV'
    for (dsy, s_), g in D[H & (D.kesit != 'HPPC25')].groupby(['dosya', 'step']):
        if g.k_kucuk.nunique() >= 3:
            D.loc[g.index, 'akim_turu'] = 'CCCV'
    D['ilk_gecis'] = 0
    for (dsy, k_, y), g in D[H & (D.akim_turu == 'CCCV')].groupby(['dosya', 'kesit', 'yon']):
        D.loc[g[g.gecis == g.gecis.min()].index, 'ilk_gecis'] = 1
    hedef = H & (D.akim_turu == 'CCCV') & (D.yon == 'sarj')
    D.loc[H, 'I_istek_A'] = np.where(D.loc[H, 'akim_turu'] == 'CCCV', D.loc[H, 'Iset_CCCV'], np.nan)
    D.loc[H, 'istek_kaynak'] = np.where(D.loc[H, 'akim_turu'] == 'CCCV', 'program', 'istek_yok_CP')
    D['C_guncel'] = D.I_istek_A.abs() / D.C25
    deg = []
    for i, r in D[H].iterrows():
        z = DIZI[r.darbe_id]
        nz = len(z['t'])
        x = darbe_tau(z['t'], z['I'], z['V'], 0, 1, nz - 1,
                      r.I_istek_A, z['isaret'], z['egim'], z['V_ok'])
        x['_i'] = i
        deg.append(x)
    X = pd.DataFrame(deg).set_index('_i')
    for c in X.columns:
        D.loc[X.index, c] = X[c]
    ek = D[H].set_index('darbe_id')[['kesit', 'akim_turu', 'ilk_gecis']]
    mL = D.tur == 'R_off'
    D.loc[mL, 'kesit'] = ek.kesit.reindex(D.loc[mL, 'eslesen_darbe_id']).to_numpy()
    D.loc[mL, 'ilk_gecis'] = ek.ilk_gecis.reindex(D.loc[mL, 'eslesen_darbe_id']).to_numpy()
    D.loc[mL, 'C_guncel'] = D.loc[mL, 'I_istek_A'].abs() / D.loc[mL, 'C25']
    D.loc[H, 'darbe_sira'] = D[H].groupby(['dosya', 'gecis', 'k_kucuk']).tt0.rank(method='first')
    D.loc[mL, 'darbe_sira'] = D[H].set_index('darbe_id').darbe_sira.reindex(D.loc[mL, 'eslesen_darbe_id']).to_numpy()
    D['onceki_15A_ara_s'] = np.nan
    for dsy, g in D[mL].groupby('dosya'):
        son = np.sort(D[hedef & (D.dosya == dsy)].t_son_abs.to_numpy())
        if len(son):
            q = np.searchsorted(son, g.t_yuk_son_abs.to_numpy(), side='right') - 1
            D.loc[g.index, 'onceki_15A_ara_s'] = np.where(q >= 0, g.t_yuk_son_abs.to_numpy() - son[np.maximum(q, 0)], np.nan)
    hp = D[H & (D.kesit == 'HPPC25')].sort_values(['dosya', 'tt0'])
    for dsy, g in hp.groupby('dosya'):
        son = None
        for i, r in g.iterrows():
            if r.yon == 'bosalma':
                son = r
            elif son is not None and r.gecis == son.gecis and r.k_kucuk == son.k_kucuk:
                D.at[i, 'L_id'] = son.L_id
                D.at[i, 'soc_nom'] = son.soc_nom
                D.at[i, 'soc_kesir'] = son.soc_kesir
    D['soc_kayma'] = 100 * D.soc_kesir - D.soc_nom
    for c in SIRA:
        if c not in D:
            D[c] = np.nan
    return D[SIRA]


def main():
    veri, cikti = sys.argv[1:3]
    dosyalar = [(p, 'test1') for p in sorted(glob.glob(os.path.join(veri, 'test1', '1_Test#1', '*_Wb_1.CSV')))] + \
               [(p, 'test2') for p in sorted(glob.glob(os.path.join(veri, 'test2', '2_Test#2', '*_Wb_1.CSV')))]
    S, KP = [], []
    for p, t in dosyalar:
        rows, kap = isle(p, t)
        S += rows
        KP += [dict(test=t, cyc_ad=int(re.search(r'Cycle(\d+)', os.path.basename(p)).group(1)), **k) for k in kap]
    D = sonra_isle(pd.DataFrame(S), pd.DataFrame(KP), duzeyler(dosyalar))
    D.to_csv(cikti, index=False)
    print(len(D), 'rows')


if __name__ == '__main__':
    main()
