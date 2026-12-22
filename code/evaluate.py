"""Evaluates all rules on the four pulse tables and writes the result tables.

Usage: python evaluate.py <folder with the pulse tables> <aktarim.csv> <output folder>
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules as M
import cases as PC
import transfer as AK


def oku_tablo(yol):
    return pd.read_csv(yol, low_memory=False)


def kararlar(S, Wt, B, esik):
    k = dict(I1=M.karar_I1(S, Wt, B, esik=esik), I2=M.karar_I2(S, Wt, B, esik=esik), I3=M.karar_I3(S, Wt, esik=max(M.ESIK_I3, esik)),
             I4=M.karar_isaret(S, Wt, B, 'F1-0', -1, esik=esik), I5=M.karar_isaret(S, Wt, B, 'K1', +1, esik=esik),
             K1_I1=M.karar_I1(S, Wt, B, model='K1', esik=esik))
    if (S.model == 'PAT-SOH-tum').any():
        k['I7'] = M.karar_I7(S)
    return k


def kok(h):
    return str(h).split(' ')[0]


def main():
    girdi, aktarim, cikti = sys.argv[1:4]
    os.makedirs(cikti, exist_ok=True)
    AKT = pd.read_csv(aktarim)
    OZ, KR, BI, GI, GH, GG, KS, ES, PR, LO, SA, BV, I6 = ([] for _ in range(13))
    for parca in ('kokam', 'otuzt', 'a123', 'rpcwby'):
        D = oku_tablo(os.path.join(girdi, PC.DOSYA[parca]))
        B = PC.BIRIMLER[parca]
        for ad, dil in [('birincil', PC.BIRINCIL[parca])] + PC.ikincil_dilimler(parca):
            W, FZn, FZn2 = PC.W_kur(parca, D, dil)
            Wp, X = PC.disla(W, T_kural=dil.get('T_kural', 'L'))
            Bd = [b for b in B if b not in dil.get('haric', [])]
            for taban in ('B1', 'B2'):
                Wt = PC.ozel_suzgec(PC.tabanla(Wp, taban), dil)
                if Wt.hucre.nunique() < 2:
                    continue
                ana = ad == 'birincil' and taban == 'B1'
                FZ = M.taze_hepsi(FZn if taban == 'B1' else FZn2, float(Wt.vL.iloc[0]))
                modeller = M.TUM_MODELLER if ana else M.CEKIRDEK + (['LNI2'] if 'M' in dil else [])
                akt = AK.aktarim_sozluk(AKT, parca, ad)
                S, P = M.birim_disi(Wt, FZ=FZ, aktarim=akt, modeller=modeller)
                if not len(S):
                    continue
                sL = M.O.gurultu({h: g.L.values for h, g in Wt.groupby('hucre')})[0]
                sH = M.O.gurultu({h: g.H.values for h, g in Wt.groupby('hucre')})[0]
                G1 = M.O.gurultu_tabani(sL, sH); tau = M.O.esik(G1)
                k = kararlar(S, Wt, Bd, M.ESIK)
                k6 = kararlar(S, Wt, Bd, M.ESIK_DUY); kt = kararlar(S, Wt, Bd, tau)
                satir = dict(parca=parca, dilim=ad, taban=taban, sL=sL, sH=sH, G1=G1, tau_eski=tau, n_dislanan=len(X),
                             n_uygun=int((~Wt.ref).sum()))
                Hc = M.gecis_hucre(S); G, z2 = M.gecis_grup(Hc, Bd)
                if parca == 'otuzt':
                    satir.update(Z2=z2['hukum'], Z2_bantta=z2['n_bantta'], Z2_dis=z2['n_kesin_disarida'])
                for kk, d in k.items():
                    satir.update({'%s_%s' % (kk, c): v for c, v in d.items() if c not in ('birimler', 'gruplar') and not (kk == 'I3' and c in ('n_arti5', 'n_eksi5'))})
                    if kk not in ('I3', 'I7'):
                        satir['%s_hukum_6' % kk] = k6[kk]['hukum']; satir['%s_hukum_tau' % kk] = kt[kk]['hukum']
                KR.append(satir)
                for m_, g in S.groupby('model'):
                    for bnt in ('sig', 'orta', 'derin', 'son'):
                        x = g[g.son] if bnt == 'son' else g[g.bant == bnt]
                        OZ.append(dict(parca=parca, dilim=ad, taban=taban, model=m_, bant=bnt, **M.ozet(x)))
                for r in P.itertuples():
                    PR.append(dict(parca=parca, dilim=ad, taban=taban, birim=r.birim, model=r.model, q=str(r.q),
                                   n_egitim=getattr(r, 'n_egitim', np.nan)))
                if not ana:
                    continue
                BI += [dict(parca=parca, model='T1-sig', **r) for r in k['I1']['birimler']]
                BI += [dict(parca=parca, model='K1', **r) for r in k['K1_I1']['birimler']]
                GI += [dict(parca=parca, **r) for r in k['I2'].get('gruplar', [])]
                GH.append(Hc.assign(parca=parca))
                if parca == 'otuzt':
                    GG.append(G.assign(hukum=z2['hukum']))
                    SA = sabit_amper(D, Wt, dil)
                KS.append(M.karsilastir(S).assign(parca=parca))
                I6.append(M.ornek_ici_fark(S, Wt).assign(parca=parca))
                ES.append(dict(parca=parca, dilim=ad, **PC.eslesme_sayimi(D, dil, W, Wp, X)))
                Wt.drop(columns=['vL', 'vH']).to_csv(os.path.join(cikti, 'cift_ayrinti_%s.csv' % parca), index=False)
                X.to_csv(os.path.join(cikti, 'dislanan_%s.csv' % parca), index=False)
                S.to_csv(os.path.join(cikti, 'S_%s.csv' % parca), index=False)
                bv = Wt[~Wt.ref & np.isfinite(Wt.H)]
                BV.append(dict(parca=parca, n=len(bv), H_buyuk_L=int((bv.H > bv.L).sum()),
                               IH_H_kucuk_IL_L=int((bv.IH * bv.H < bv.IL * bv.L).sum())))
                for b in Bd:
                    W2 = Wt[Wt.birim != b]
                    if W2.birim.nunique() < 2:
                        continue
                    S2, _ = M.birim_disi(W2, FZ=FZ, aktarim=akt, modeller=M.CEKIRDEK)
                    k2 = kararlar(S2, W2, [x for x in Bd if x != b], M.ESIK)
                    LO.append(dict(parca=parca, cikan=b, **{kk: d['hukum'] for kk, d in k2.items()}))
        print(parca, 'done', flush=True)
    KR, LO = pd.DataFrame(KR), pd.DataFrame(LO)
    # sensitive: the decision changes with the 6% or the noise-based threshold or, in the primary case, when a unit is removed
    for kk in ('I1', 'I2', 'I4', 'I5'):
        duy = []
        for r in KR.itertuples():
            h = [getattr(r, kk + '_hukum'), getattr(r, kk + '_hukum_6'), getattr(r, kk + '_hukum_tau')]
            if r.dilim == 'birincil' and r.taban == 'B1':
                h += list(LO[LO.parca == r.parca][kk])
            duy.append(len({str(x).split(' ')[0] for x in h}) > 1)
        KR[kk + '_duyarli'] = duy
    for ad, T in (('kararlar', KR), ('birim_birakmali', LO), ('puan_ozet', OZ), ('birim_I1', BI), ('grup_I2', GI), ('eslesme', ES),
                  ('parametreler', PR), ('sabit_amper_otuzt', SA), ('bv_sinir', BV)):
        pd.DataFrame(T).to_csv(os.path.join(cikti, ad + '.csv'), index=False)
    for ad, T in (('gecis_hucre', GH), ('gecis_grup', GG), ('karsilastirma', KS), ('I6_ornek_ici_fark', I6)):
        pd.concat(T, ignore_index=True).to_csv(os.path.join(cikti, ad + '.csv'), index=False)


def sabit_amper(D, Wt, dil):
    """30T set: aged resistance at the ampere value that 6C had in the fresh cell, interpolated over ln(I) where two complete pulses bracket it."""
    s = str(dil['sure']); Rk = 'R_%ss_%s' % (s, dil['taban'])
    rows = []
    for r in Wt[~Wt.ref].itertuples():
        hedef = float(Wt[(Wt.hucre == r.hucre) & Wt.ref].IH.iloc[0]) if ((Wt.hucre == r.hucre) & Wt.ref).any() else np.nan
        P = []
        for c in (2.0, 6.0, 10.0):
            x = PC._sec(D, 'otuzt', ('sarj', c))
            x = x[(x.hucre == r.hucre) & (x.kontrol == r.kontrol) & (x.sira_soc == r.sira_soc)]
            if len(x) and int(PC._tam(x, s).iloc[0]) == 1 and np.isfinite(x[Rk].iloc[0]):
                ist = PC._kol(x, 'I_istek_A').iloc[0]
                P.append((abs(float(ist)) if np.isfinite(ist) else abs(float(x.I_med_A.iloc[0])), float(x[Rk].iloc[0]) / 1000.0))
        P.sort()
        R_s = np.nan; destek = 'yok'
        for (i1, r1), (i2, r2) in zip(P[:-1], P[1:]):
            if i1 <= hedef <= i2 and i2 > i1:
                R_s = r1 + (r2 - r1) * (np.log(hedef) - np.log(i1)) / (np.log(i2) - np.log(i1)); destek = '%.2f-%.2f A' % (i1, i2)
        rows.append(dict(hucre=r.hucre, birim=r.birim, kontrol_sira=r.kontrol_sira, u=r.u, hedef_A=hedef, R_sabit=R_s,
                         v_sabit=np.log(R_s / r.H0) if np.isfinite(R_s) else np.nan, destek=destek))
    return rows


if __name__ == '__main__':
    main()
