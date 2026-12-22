"""30T set: table of the discharge pulses (1C, 4C, 8C, 11.5C) used for table S5.

Usage: python extract_30T_discharge.py <30T folder> <output folder>
"""
import sys, os, re, csv
import numpy as np
import scipy.io as sio

VERI, CIKTI = sys.argv[1], sys.argv[2]
KLASOR = [('hppc-cc', 'CC'), ('hppc-cc2', 'CC2'), ('hppc-boost', 'BOOST'),
          ('hppc-bcnp', 'BCNP'), ('hppc-bcnp1s', 'BCNP1s'), ('hppc-bcr', 'BCR')]
SOC_SIRA = [100, 95, 90, 80, 70, 60, 50, 40, 30, 20, 15, 10, 5]
DUZEY = np.array([1.0, 4.0, 8.0, 11.5])
I_ESIK = -1.5
SURE_MIN = 5.0
DINLENME_I = 0.02


def oku(yol):
    m = sio.loadmat(yol, squeeze_me=True, struct_as_record=False)['meas']
    return (np.asarray(m.Time, float), np.asarray(m.Current, float), np.asarray(m.Voltage, float),
            np.asarray(m.Ah, float), np.asarray(m.Battery_temp_DegC, float), str(m.description))


def kosular(maske):
    d = np.diff(np.concatenate(([0], maske.astype(int), [0])))
    bas = np.where(d == 1)[0]
    son = np.where(d == -1)[0] - 1
    return list(zip(bas, son))


def darbe_bilgi(t, I, V, Ah, T, a, b, onceki_son):
    v0 = a - 1
    while v0 >= 0 and abs(I[v0]) >= DINLENME_I:
        v0 -= 1
    ara_akim = (a - 1 - v0) > 0
    t_on, V0 = t[v0], V[v0]
    r0 = v0
    while r0 - 1 >= 0 and abs(I[r0 - 1]) < DINLENME_I:
        r0 -= 1
    dinlenme = t_on - t[r0]
    ri = np.arange(r0, v0 + 1)
    W = 120.0 if dinlenme >= 2000.0 else 60.0
    sec = ri[t[ri] >= t_on - W - 0.5]
    egim = float(np.polyfit(t[sec] - t_on, V[sec], 1)[0]) if (len(sec) >= 2 and t[sec[-1]] - t[sec[0]] > 10.0) else float('nan')
    idx = np.arange(a, b + 1)
    tr = t[idx] - t_on
    Ii, Vi = I[idx], V[idx]
    R = (V0 - Vi) / np.abs(Ii) * 1000.0
    Ve = V0 + egim * tr
    Re = (Ve - Vi) / np.abs(Ii) * 1000.0
    j1 = int(np.argmin(np.abs(tr - 1.0)))
    j1o = j1 - 1 if j1 > 0 else j1
    k = int(np.searchsorted(tr, 1.0, side='right')) - 1
    if 0 <= k < len(tr) - 1:
        w = (1.0 - tr[k]) / (tr[k + 1] - tr[k])
        R1a = R[k] + w * (R[k + 1] - R[k])
        R1ae = Re[k] + w * (Re[k + 1] - Re[k])
    else:
        R1a = R1ae = float('nan')
    ilk1 = tr <= 1.0
    I_med1s = float(np.median(Ii[ilk1])) if ilk1.any() else float(Ii[0])
    I_med = float(np.median(Ii))
    sure = t[b] - t_on
    rampa = int(ara_akim or abs(Ii[0]) < 0.9 * abs(I_med1s))
    sapma = abs(Ii[-1] - I_med1s) / abs(I_med1s)
    Vmin = float(Vi.min())
    neden = []
    if sure < 9.5:
        neden.append('kisa')
    if sapma > 0.02:
        neden.append('kisilmis')
    if Vmin <= 2.505:
        neden.append('Vmin')
    dt = np.diff(np.concatenate(([t_on], t[idx])))
    Q = float(np.sum(np.abs(Ii) * dt) / 3600.0)
    E = float(np.sum(np.abs(Ii) * (V0 - Vi) * dt))
    Q1 = float(np.sum((np.abs(Ii) * dt)[ilk1]) / 3600.0)
    E1 = float(np.sum((np.abs(Ii) * (V0 - Vi) * dt)[ilk1]))
    T_on = float(np.mean(T[max(r0, v0 - 4):v0 + 1]))
    T_ilk1 = float(np.mean(T[idx][ilk1])) if ilk1.any() else float('nan')
    T_son = float(np.mean(T[idx][-10:]))
    T_max = float(np.max(T[idx]))
    sonra = np.arange(b + 1, min(len(t), b + 400))
    sonra = sonra[(t[sonra] <= t[b] + 20.0)]
    sonra = sonra[np.abs(I[sonra]) < DINLENME_I]
    T_sonra = float(np.mean(T[sonra])) if len(sonra) else float('nan')
    pen = np.arange(onceki_son + 1, v0 + 1) if onceki_son is not None else np.arange(0, v0 + 1)
    max_sarj = float(np.max(I[pen])) if len(pen) else float('nan')
    net_Ah = float(Ah[v0] - Ah[pen[0]]) if len(pen) else float('nan')
    s1 = r0 - 1
    if s1 >= 0:
        s0 = s1
        while s0 - 1 >= 0 and abs(I[s0 - 1]) >= DINLENME_I and np.sign(I[s0 - 1]) == np.sign(I[s1]):
            s0 -= 1
        onc_I = float(np.median(I[s0:s1 + 1]))
        onc_sure = float(t[s1] - t[s0])
    else:
        onc_I = onc_sure = float('nan')
    return dict(
        I_med=I_med, I_ilk=float(Ii[0]), I_son=float(Ii[-1]), I_med1s=I_med1s, sure=sure, n=len(idx),
        bosluk=float(tr[0]), rampa=rampa, gecerli=int(not neden), gecersiz_neden='+'.join(neden),
        akim_sapma=float(sapma), Ah0=float(Ah[v0]), V0=float(V0), dinlenme=float(dinlenme), egim_V_s=egim,
        Vmin=Vmin, R_ilk=float(R[0]), R_1s=float(R[j1]), R_10s=float(R[-1]),
        t_ilk=float(tr[0]), t_1s=float(tr[j1]), t_10s=float(tr[-1]),
        R_1s_once=float(R[j1o]), t_1s_once=float(tr[j1o]), R_1s_ara=float(R1a),
        R_ilk_V0e=float(Re[0]), R_1s_V0e=float(Re[j1]), R_10s_V0e=float(Re[-1]), R_1s_ara_V0e=float(R1ae),
        dV_1s=float(V0 - Vi[j1]), dV_10s=float(V0 - Vi[-1]),
        Q_Ah=Q, Q1_Ah=Q1, E_J=E, E1_J=E1,
        T_on=T_on, T_ilk1=T_ilk1, T_son=T_son, T_max=T_max, T_sonra=T_sonra,
        gecmis_max_sarj_A=max_sarj, gecmis_net_Ah=net_Ah, onceki_adim_I=onc_I, onceki_adim_sure=onc_sure,
        t_on_mutlak=float(t_on))


satirlar, dosyalar = [], []
for kl, prot in KLASOR:
    yol = os.path.join(VERI, kl)
    adlar = sorted([f for f in os.listdir(yol) if f.endswith('.mat')], key=lambda f: int(re.search(r'#(\d+)', f).group(1)))
    for f in adlar:
        cyc = int(re.search(r'#(\d+)', f).group(1))
        t, I, V, Ah, T, aciklama = oku(os.path.join(yol, f))
        ks = [(a, b) for a, b in kosular(I < I_ESIK) if t[b] - t[a] >= SURE_MIN]
        kisa = [(a, b) for a, b in kosular(I < I_ESIK) if t[b] - t[a] < SURE_MIN]
        darbe = []
        onceki = None
        for a, b in ks:
            d = darbe_bilgi(t, I, V, Ah, T, a, b, onceki)
            onceki = b
            darbe.append(d)
        blok_rest, bno = [], 0
        for d in darbe:
            if d['dinlenme'] >= 2000.0 or bno == 0:
                bno += 1
            blok_rest.append(bno)
        boy = [blok_rest.count(x) for x in range(1, bno + 1)]
        ilkler = [darbe[i]['I_med'] for i in range(len(darbe)) if i == 0 or blok_rest[i] != blok_rest[i - 1]]
        I1C = abs(float(np.median(ilkler)))
        for i, d in enumerate(darbe):
            oran = abs(d['I_med']) / I1C
            duz = float(DUZEY[np.argmin(np.abs(DUZEY - oran))])
            bs = i // 4 + 1
            d.update(prot=prot, cyc=cyc, dosya=f, I1C=I1C, blok=bs, blok_dinlenme=blok_rest[i],
                     soc_nom=SOC_SIRA[bs - 1] if bs <= len(SOC_SIRA) else -1, duzey=duz, oran_I=oran,
                     sira=i % 4 + 1, duzey_sira=float(DUZEY[i % 4]))
            satirlar.append(d)
        dosyalar.append(dict(prot=prot, cyc=cyc, dosya=f, aciklama=aciklama, n_ornek=len(t), I1C=I1C,
                             n_darbe=len(darbe), n_blok_sira=(len(darbe) + 3) // 4, n_blok_dinlenme=bno,
                             blok_boylari=' '.join(map(str, boy)), sira_dinlenme_ayni=int(all(d['blok'] == d['blok_dinlenme'] for d in darbe)),
                             n_kisa_kosu=len(kisa), Ah_min=float(Ah.min()), Ah_max=float(Ah.max()), V_son=float(V[-1]),
                             V_min_dosya=float(V.min()), T_ort=float(np.mean(T)), T_min=float(T.min()), T_max=float(T.max()),
                             sure_h=float((t[-1] - t[0]) / 3600.0)))

ilk = {}
for d in dosyalar:
    p = d['prot']
    if p not in ilk or d['cyc'] < ilk[p]['cyc']:
        ilk[p] = d
for d in dosyalar:
    d['SOH_I'] = d['I1C'] / ilk[d['prot']]['I1C']
    d['kap_Ah'] = -d['Ah_min']
    d['SOH_C'] = d['kap_Ah'] / ilk[d['prot']]['kap_Ah']
fk = {(d['prot'], d['cyc']): d for d in dosyalar}
for r in satirlar:
    f = fk[(r['prot'], r['cyc'])]
    r['SOH_I'] = f['SOH_I']
    r['kap_Ah'] = f['kap_Ah']
    r['SOH_C'] = f['SOH_C']

ON = ['prot', 'cyc', 'blok', 'duzey', 'sira', 'duzey_sira', 'soc_nom', 'SOH_I', 'SOH_C', 'kap_Ah', 'I1C', 'oran_I', 'blok_dinlenme']
alan = ON + [k for k in satirlar[0] if k not in ON and k != 'dosya'] + ['dosya']
os.makedirs(CIKTI, exist_ok=True)
with open(os.path.join(CIKTI, '30T_discharge_pulses.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=alan)
    w.writeheader()
    for r in satirlar:
        w.writerow({k: r[k] for k in alan})
alan2 = list(dosyalar[0].keys())
with open(os.path.join(CIKTI, '30T_discharge_files.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=alan2)
    w.writeheader()
    w.writerows(dosyalar)
print('files', len(dosyalar), 'pulses', len(satirlar), 'valid', sum(r['gecerli'] for r in satirlar),
      'rampa', sum(r['rampa'] for r in satirlar))
print('files with a block size other than 4:', [(d['prot'], d['cyc'], d['blok_boylari']) for d in dosyalar if d['blok_boylari'] != ' '.join(['4'] * 13)])
print('files in which order and rest give different blocks:', [(d['prot'], d['cyc']) for d in dosyalar if not d['sira_dinlenme_ayni']])
print('files with a short run (<5 s):', sum(1 for d in dosyalar if d['n_kisa_kosu']))
