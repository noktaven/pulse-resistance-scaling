"""Prediction rules, error measures and decision rules (article, sections 2.4 to 2.6, tables S4, S16 and S17).

Rule names are explained in README.md. "sig" and "tum": coefficients from shallow records or from all ages of the other units.
birim_disi() predicts every unit with coefficients learned from the other units.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar, brentq
import bv as O

NAN = float('nan')
ESIK = 5.0
ESIK_DUY = 6.0
ESIK_I3 = 6.0
EN_AZ_CIFT = 2
SIG_UST, ORTA_ALT, DERIN_ALT, SIG_ALT = 0.6, 0.6, 0.8, 0.2
FARK_MARJ = 2.0
X_ORTUK = (-0.5, 3.0)
KARSILANDI, KARSILANMADI, SINANAMAZ, HESAPLANAMADI = 'karsilandi', 'karsilanmadi', 'sinanamaz', 'hesaplanamadi'


def bant(u):
    return O.bant(u)


TUM_MODELLER = ['L', 'HaL-tum', 'F1-O-tum', 'HaL-sig', 'F1-O-sig', 'F1-O-neg', 'H0', 'K1', 'TOPLAM', 'T1-sig', 'T1-tum',
                'T2-tum', 'DOG-tum', 'T2-sig', 'DOG-sig', 'T1-akt', 'T2-akt', 'F1-0', 'F1-aL-0-tum', 'F1-g-tum',
                'PAT-SOH-tum', 'PAT-u-tum', 'F1-aL-0-sig', 'F1-g-sig', 'PAT-SOH-sig', 'PAT-u-sig', 'PAT-ortuk',
                'IKI-tum', 'TAFEL-D-tum', 'USTEL-D-tum', 'IKI-sig', 'TAFEL-D-sig', 'USTEL-D-sig', 'TAFEL-T', 'USTEL-T',
                'LNI2']
CEKIRDEK = ['L', 'HaL-tum', 'F1-O-tum', 'H0', 'K1', 'TOPLAM', 'T1-sig', 'T1-tum', 'T2-tum', 'DOG-tum', 'T2-sig',
            'DOG-sig', 'T1-akt', 'T2-akt', 'F1-0', 'F1-aL-0-tum', 'F1-g-tum', 'PAT-SOH-tum', 'PAT-u-tum', 'IKI-tum']


def _beta(u, v, n_min=2):
    """Exponent of the power-law rule: least squares through the origin."""
    u = np.asarray(u, float); v = np.asarray(v, float); m = np.isfinite(u) & np.isfinite(v)
    if m.sum() < n_min or np.sum(u[m] ** 2) <= 0:
        return NAN
    return float(np.sum(u[m] * v[m]) / np.sum(u[m] ** 2))


def _ab(u, v, n_min=3):
    """Coefficients of the curved rule v = a u + b u^2."""
    u = np.asarray(u, float); v = np.asarray(v, float); m = np.isfinite(u) & np.isfinite(v)
    if m.sum() < n_min:
        return (NAN, NAN)
    X = np.column_stack([u[m], u[m] ** 2])
    if np.linalg.matrix_rank(X) < 2:
        return (NAN, NAN)
    a, b = np.linalg.lstsq(X, v[m], rcond=None)[0]
    return (float(a), float(b))


def _rel_ls(A, H, n_min):
    """Relative least squares."""
    A = np.asarray(A, float); H = np.asarray(H, float)
    m = np.all(np.isfinite(A), axis=1) & np.isfinite(H) & (H > 0)
    if m.sum() < max(n_min, A.shape[1]):
        return None
    X = A[m] / H[m][:, None]
    if np.linalg.matrix_rank(X) < A.shape[1]:
        return None
    return np.linalg.lstsq(X, np.ones(m.sum()), rcond=None)[0]


def _bv(Rw, L, IL, IH, a, vL, vH):
    p, ok = O.tahmin_L(Rw, L, IL, IH, a, vL, vH)
    return np.where(ok, p, NAN), ok


def _cik(n, p, ok, neden):
    p = np.asarray(p, float) * np.ones(n)
    ok = (np.asarray(ok, bool) * np.ones(n, bool)) & np.isfinite(p) & (np.nan_to_num(p, nan=-1.0) > 0)
    return np.where(ok, p, NAN), ok, np.where(ok, '', neden)


def _a(W, c):
    return W[c].to_numpy(float)


def taze_hepsi(FZnokta, v=O.VT2):
    """Fits to the fresh resistances of every cell."""
    FZ = {}
    for h, (I, R) in FZnokta.items():
        I = np.abs(np.asarray(I, float)); R = np.asarray(R, float); m = np.isfinite(I) & np.isfinite(R) & (R > 0)
        I, R = I[m], R[m]
        if len(I) < 2:
            continue
        a1 = O.taze_uyum(I, R, 1.0, v)
        a1['Rw_sinirda'] = bool(a1['Rw'] <= 0.0)
        aL = {q: O.taze_uyum(I, R, q, v)['Rw'] for q in O.ALAR}
        q = _rel_ls(np.column_stack([np.ones(len(I)), 1.0 / I]), R, 2)
        taf = None if q is None else dict(Rinf=float(q[0]), B=float(q[1]))
        ust = None
        if len(I) >= 3:
            en = None
            for k in np.exp(np.linspace(np.log(1e-4), np.log(10.0), 400)):
                q = _rel_ls(np.column_stack([np.ones(len(I)), np.exp(-k * I)]), R, 3)
                if q is None:
                    continue
                kay = float(np.sum((np.column_stack([np.ones(len(I)), np.exp(-k * I)]) @ q / R - 1) ** 2))
                if en is None or kay < en[0]:
                    en = (kay, float(q[0]), float(q[1]), float(k))
            if en is not None:
                ust = dict(Rinf=en[1], B=en[2], k=en[3])
        FZ[h] = dict(I=I, R=R, a1=a1, aL=aL, taf=taf, ust=ust)
    return FZ


def _f1o_ogren(tr, serbest=False):
    L, H, IL, IH, vL, vH = (_a(tr, c) for c in ('L', 'H', 'IL', 'IH', 'vL', 'vH'))
    m = np.isfinite(L) & np.isfinite(H) & (H > 0) & (L > 0)
    if m.sum() < 3:
        return None
    L, H, IL, IH, vL, vH = L[m], H[m], IL[m], IH[m], vL[m], vH[m]
    Lmin = float(L.min())

    def f(x):
        p, ok = _bv(np.full(len(L), x[0]), L, IL, IH, np.full(len(L), x[1]), vL, vH)
        return float(np.mean(np.where(ok, (p / H - 1) ** 2, 1.0)))
    bnd = [(None if serbest else 0.0, Lmin * (1 - 1e-9)), (0.1, 30.0)]
    r = min((minimize(f, [c * Lmin, al], method='Nelder-Mead', bounds=bnd,
                      options=dict(xatol=1e-10, fatol=1e-15, maxiter=6000))
             for c in (0.2, 0.4, 0.6) for al in (1.0, 3.0, 6.0)), key=lambda z: z.fun)
    return (float(r.x[0]), float(r.x[1]))


def _alfa_ogren(tr, FZ):
    k = []
    for q in O.ALAR:
        Rw = tr.hucre.map({h: v['aL'][q] for h, v in FZ.items()}).to_numpy(float)
        p, ok = _bv(Rw, _a(tr, 'L'), _a(tr, 'IL'), _a(tr, 'IH'), np.full(len(tr), q), _a(tr, 'vL'), _a(tr, 'vH'))
        k.append(float(np.mean(np.where(ok, (p / _a(tr, 'H') - 1) ** 2, 1.0))))
    return float(O.ALAR[int(np.argmin(k))])


def _f1g_tahmin(W, FZ, g):
    Rw0 = W.hucre.map({h: v['a1']['Rw'] for h, v in FZ.items()}).to_numpy(float)
    return _bv(Rw0 * np.exp(g * _a(W, 'u')), _a(W, 'L'), _a(W, 'IL'), _a(W, 'IH'), np.ones(len(W)), _a(W, 'vL'), _a(W, 'vH'))


def _f1g_ogren(tr, FZ):
    if len(tr) < 2:
        return None
    H = _a(tr, 'H')

    def f(g):
        p, ok = _f1g_tahmin(tr, FZ, g)
        return float(np.mean(np.where(ok, (p / H - 1) ** 2, 1.0)))
    gs = np.linspace(-3, 3, 121); k = [f(g) for g in gs]; j = int(np.argmin(k))
    r = minimize_scalar(f, bounds=(gs[max(j - 1, 0)], gs[min(j + 1, 120)]), method='bounded', options=dict(xatol=1e-9))
    return float(r.x) if r.fun <= k[j] else float(gs[j])


def pat_R(I, x, Rw0, I00, aR, ac, v):
    I = np.asarray(I, float); x = np.asarray(x, float)
    return Rw0 * (1 + aR * x) + v / I * np.arcsinh(I / (2 * I00) * (1 + ac * x))


def _pat_x(W, kip):
    return _a(W, 'u') if kip in ('u', 'ortuk') else (1 - W.kap / W.kap0).to_numpy(float)


def _pat_ogren(tr_o, FZ, kip):
    Rw0 = tr_o.hucre.map({k: v['a1']['Rw'] for k, v in FZ.items()}).to_numpy(float)
    I00 = tr_o.hucre.map({k: v['a1']['I0'] for k, v in FZ.items()}).to_numpy(float)
    x = _pat_x(tr_o, kip)
    L, H, IL, IH, vL, vH = (_a(tr_o, c) for c in ('L', 'H', 'IL', 'IH', 'vL', 'vH'))
    m = np.isfinite(x) & np.isfinite(L) & np.isfinite(H) & np.isfinite(Rw0) & np.isfinite(I00)
    if m.sum() < 3:
        return None
    xm = x[m]

    def f(p):
        aR, ac = p
        if np.any(1 + ac * xm <= 0) or np.any(1 + aR * xm < 0):
            return 1e6
        with np.errstate(all='ignore'):
            rl = pat_R(IL[m], xm, Rw0[m], I00[m], aR, ac, vL[m]); rh = pat_R(IH[m], xm, Rw0[m], I00[m], aR, ac, vH[m])
        if np.any(~np.isfinite(rl)) or np.any(~np.isfinite(rh)):
            return 1e6
        return float(np.mean((rl / L[m] - 1) ** 2) + np.mean((rh / H[m] - 1) ** 2))
    r = min((minimize(f, [a0, c0], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-15, maxiter=4000))
             for a0 in (0.0, 1.0, 3.0) for c0 in (0.0, 2.0, 6.0)), key=lambda z: z.fun)
    if r.fun >= 1e6:
        return None
    return (float(r.x[0]), float(r.x[1]), float(np.nanmin(xm)), float(np.nanmax(xm)))


def _pat_tahmin(te, FZ, q, kip):
    """Patent form: solves the age variable from L and predicts H; no value if there is no root or more than one."""
    aR, ac, xlo, xhi = q
    n = len(te); out = np.full(n, NAN); ok = np.zeros(n, bool); ned = np.full(n, '', dtype=object)
    xh = np.full(n, NAN); dd = np.zeros(n, bool)
    aralik = (0.0, 1.0) if kip == 'SOH' else X_ORTUK
    xs = np.linspace(aralik[0], aralik[1], 601)
    for i, r in enumerate(te.itertuples()):
        f = FZ[r.hucre]['a1']; Rw0, I00 = f['Rw'], f['I0']
        if kip == 'u':
            x = r.u
            if not (1 + ac * x > 0 and 1 + aR * x >= 0):
                ned[i] = 'kisit_ihlali'; continue
        else:
            gecerli = (1 + ac * xs > 0) & (1 + aR * xs >= 0)
            with np.errstate(all='ignore'):
                gs = pat_R(r.IL, xs, Rw0, I00, aR, ac, r.vL) - r.L
            gs = np.where(gecerli & np.isfinite(gs), gs, NAN)
            sifir = np.flatnonzero(gs == 0)
            j = np.flatnonzero(np.isfinite(gs[:-1]) & np.isfinite(gs[1:]) & (np.sign(gs[:-1]) * np.sign(gs[1:]) < 0))
            nk = len(j) + len(sifir)
            if nk == 0:
                ned[i] = 'kok_yok'; continue
            if nk > 1:
                ned[i] = 'cok_kok'; continue
            x = float(xs[sifir[0]]) if len(sifir) else brentq(lambda z: pat_R(r.IL, z, Rw0, I00, aR, ac, r.vL) - r.L, xs[j[0]], xs[j[0] + 1])
        p = float(pat_R(r.IH, x, Rw0, I00, aR, ac, r.vH))
        if np.isfinite(p) and p > 0:
            out[i] = p; ok[i] = True; xh[i] = x; dd[i] = bool(x < xlo - 1e-12 or x > xhi + 1e-12)
        else:
            ned[i] = 'gecersiz_deger'
    return out, ok, ned, xh, dd


def _ustel_ogren(tr):
    L, H, IL, IH = (_a(tr, c) for c in ('L', 'H', 'IL', 'IH'))
    m = np.isfinite(L) & np.isfinite(H) & (H > 0)
    if m.sum() < 3:
        return None
    L, H, IL, IH = L[m], H[m], IL[m], IH[m]

    def f(x):
        p = x[0] + (L - x[0]) * np.exp(-x[1] * (IH - IL))
        return float(np.mean((p / H - 1) ** 2))
    r = min((minimize(f, [c * L.min(), k0], method='Nelder-Mead', bounds=[(None, None), (0.0, 10.0)],
                      options=dict(xatol=1e-10, fatol=1e-15, maxiter=4000))
             for c in (0.0, 0.5) for k0 in (0.01, 0.1, 1.0)), key=lambda z: z.fun)
    return (float(r.x[0]), float(r.x[1]))


def _aktarim_al(aktarim, g):
    if aktarim is None:
        return None
    if isinstance(aktarim, dict) and 'beta_sig' in aktarim:
        return aktarim
    return aktarim.get(g) if isinstance(aktarim, dict) else None


def birim_disi(W, FZ=None, aktarim=None, modeller=None):
    """Predictions for each held-out unit. Returns the predictions and the learned coefficients."""
    modeller = modeller or CEKIRDEK
    S, P = [], []
    for g in sorted(W.birim.unique()):
        te = W[(W.birim == g) & ~W.ref].copy()
        if len(te) == 0:
            continue
        tr = W[(W.birim != g) & ~W.ref]
        tr_o = W[W.birim != g]
        TR = {'tum': tr, 'sig': tr[(tr.u > 0) & (tr.u < SIG_UST)]}
        TRO = {'tum': tr_o, 'sig': tr_o[tr_o.u < SIG_UST]}
        n = len(te); H0, L0, L, u = _a(te, 'H0'), _a(te, 'L0'), _a(te, 'L'), _a(te, 'u')
        IL, IH = _a(te, 'IL'), _a(te, 'IH')
        poz = (L > 0) & (L0 > 0) & (H0 > 0)
        T = {}

        def koy(ad, p, ok, neden, **ek):
            T[ad] = _cik(n, p, ok, neden) + (ek,)

        for m in modeller:
            v = m.rsplit('-', 1)[1] if m.endswith(('-tum', '-sig')) else 'tum'
            if m == 'L':
                koy(m, L, L > 0, 'girdi')
            elif m == 'H0':
                koy(m, H0, H0 > 0, 'girdi')
            elif m == 'K1':
                koy(m, H0 * L / L0, poz, 'girdi')
            elif m == 'TOPLAM':
                koy(m, H0 + L - L0, poz, 'girdi')
            elif m in ('T1-sig', 'T1-tum'):
                b = _beta(TR[v].u, TR[v].v, 2); P.append(dict(birim=g, model=m, q=b, n_egitim=len(TR[v])))
                koy(m, H0 * np.exp(b * u), np.isfinite(b) & poz, 'egitim_yetersiz')
            elif m in ('T2-sig', 'T2-tum'):
                a, b = _ab(TR[v].u, TR[v].v, 3); P.append(dict(birim=g, model=m, q=(a, b), n_egitim=len(TR[v]),
                                                              n_derin_egitim_birim=int(TR[v][TR[v].u >= DERIN_ALT].birim.nunique())))
                koy(m, H0 * np.exp(a * u + b * u ** 2), np.isfinite(a) & poz, 'egitim_yetersiz')
            elif m in ('DOG-sig', 'DOG-tum'):
                x = TR[v]
                Hx = _a(x, 'H'); aa = (_a(x, 'H0') - Hx) / Hx; bb = (_a(x, 'L') - _a(x, 'L0')) / Hx
                mm = np.isfinite(aa) & np.isfinite(bb)
                c = float(-np.sum(aa[mm] * bb[mm]) / np.sum(bb[mm] ** 2)) if mm.sum() >= 2 and np.sum(bb[mm] ** 2) > 0 else NAN
                P.append(dict(birim=g, model=m, q=c, n_egitim=int(mm.sum())))
                koy(m, H0 + c * (L - L0), np.isfinite(c) & poz, 'egitim_yetersiz')
            elif m in ('HaL-sig', 'HaL-tum'):
                x = TRO[v]; q = _rel_ls(np.column_stack([np.ones(len(x)), _a(x, 'L')]), _a(x, 'H'), 3)
                P.append(dict(birim=g, model=m, q=None if q is None else tuple(map(float, q)), n_egitim=len(x)))
                if q is None:
                    koy(m, np.full(n, NAN), np.zeros(n, bool), 'egitim_yetersiz')
                else:
                    koy(m, q[0] + q[1] * L, L > 0, 'girdi')
            elif m in ('T1-akt', 'T2-akt'):
                ak = _aktarim_al(aktarim, g)
                if ak is None:
                    continue
                p = H0 * np.exp(ak['beta_sig'] * u) if m == 'T1-akt' else H0 * np.exp(ak['a'] * u + ak['b'] * u ** 2)
                koy(m, p, poz, 'girdi')
            elif m.startswith(('F1', 'PAT', 'TAFEL-T', 'USTEL-T')):
                if not FZ:
                    continue
                eksik_te = ~te.hucre.isin(list(FZ)).to_numpy()
                if m == 'F1-0':
                    Rw = te.hucre.map({h: d['a1']['Rw'] for h, d in FZ.items()}).to_numpy(float)
                    p, ok = _bv(Rw, L, IL, IH, np.ones(n), _a(te, 'vL'), _a(te, 'vH'))
                    koy(m, p, ok & ~eksik_te, np.where(eksik_te, 'taze_yok', 'L_Rw_alti'))
                elif m.startswith('F1-O'):
                    xo = TRO['tum' if m == 'F1-O-neg' else v]
                    xo = xo[xo.hucre.notna()]
                    q = _f1o_ogren(xo, serbest=(m == 'F1-O-neg')); P.append(dict(birim=g, model=m, q=q, n_egitim=len(xo)))
                    if q is None:
                        koy(m, np.full(n, NAN), np.zeros(n, bool), 'egitim_yetersiz'); continue
                    p, ok = _bv(np.full(n, q[0]), L, IL, IH, np.full(n, q[1]), _a(te, 'vL'), _a(te, 'vH'))
                    koy(m, p, ok, 'L_Rw_alti')
                elif m.startswith('F1-aL-0'):
                    x = TR[v]; x = x[x.hucre.isin(list(FZ))]
                    if len(x) < 2:
                        koy(m, np.full(n, NAN), np.zeros(n, bool), 'egitim_yetersiz'); continue
                    q = _alfa_ogren(x, FZ); P.append(dict(birim=g, model=m, q=q, n_egitim=len(x)))
                    Rw = te.hucre.map({h: d['aL'][q] for h, d in FZ.items()}).to_numpy(float)
                    p, ok = _bv(Rw, L, IL, IH, np.full(n, q), _a(te, 'vL'), _a(te, 'vH'))
                    koy(m, p, ok & ~eksik_te, np.where(eksik_te, 'taze_yok', 'L_Rw_alti'))
                elif m.startswith('F1-g'):
                    x = TR[v]; x = x[x.hucre.isin(list(FZ))]
                    q = _f1g_ogren(x, FZ); P.append(dict(birim=g, model=m, q=q, n_egitim=len(x)))
                    if q is None or eksik_te.any():
                        koy(m, np.full(n, NAN), np.zeros(n, bool), 'egitim_yetersiz' if q is None else 'taze_yok'); continue
                    p, ok = _f1g_tahmin(te, FZ, q)
                    koy(m, p, ok, 'L_Rw_alti')
                elif m.startswith('PAT'):
                    kip = 'SOH' if m.startswith('PAT-SOH') else ('ortuk' if m == 'PAT-ortuk' else 'u')
                    xo = TRO['tum' if m == 'PAT-ortuk' else v]
                    xo = xo[xo.hucre.isin(list(FZ))]
                    if kip == 'SOH' and ('kap' not in W or not np.isfinite(_a(xo, 'kap')).any()):
                        continue
                    if eksik_te.any():
                        koy(m, np.full(n, NAN), np.zeros(n, bool), 'taze_yok'); continue
                    q = _pat_ogren(xo, FZ, 'u' if kip == 'ortuk' else kip); P.append(dict(birim=g, model=m, q=q, n_egitim=len(xo)))
                    if q is None:
                        koy(m, np.full(n, NAN), np.zeros(n, bool), 'egitim_yetersiz'); continue
                    p, ok, ned, xh, dd = _pat_tahmin(te, FZ, q, kip)
                    koy(m, p, ok, ned, x_hat=xh, destek_disi=dd)
                elif m == 'TAFEL-T':
                    Ri = te.hucre.map({h: (d['taf'] or {}).get('Rinf', NAN) for h, d in FZ.items()}).to_numpy(float)
                    koy(m, Ri + (L - Ri) * IL / IH, np.isfinite(Ri), 'taze_uyum_yok')
                elif m == 'USTEL-T':
                    Ri = te.hucre.map({h: (d['ust'] or {}).get('Rinf', NAN) for h, d in FZ.items()}).to_numpy(float)
                    k = te.hucre.map({h: (d['ust'] or {}).get('k', NAN) for h, d in FZ.items()}).to_numpy(float)
                    koy(m, Ri + (L - Ri) * np.exp(-k * (IH - IL)), np.isfinite(Ri) & np.isfinite(k), 'taze_uyum_yok')
            elif m.startswith('IKI'):
                if 'L1' not in W:
                    continue
                x = TR[v]; q = None
                Hx = _a(x, 'H'); d1 = _a(x, 'L1') - _a(x, 'L1_0'); d2 = (_a(x, 'L') - _a(x, 'L1')) - (_a(x, 'L0') - _a(x, 'L1_0'))
                y = 1 - _a(x, 'H0') / Hx; A = np.column_stack([d1 / Hx, d2 / Hx]); mm = np.all(np.isfinite(A), 1) & np.isfinite(y)
                if mm.sum() >= 3 and np.linalg.matrix_rank(A[mm]) == 2:
                    q = np.linalg.lstsq(A[mm], y[mm], rcond=None)[0]
                P.append(dict(birim=g, model=m, q=None if q is None else tuple(map(float, q)), n_egitim=int(mm.sum())))
                if q is None:
                    koy(m, np.full(n, NAN), np.zeros(n, bool), 'egitim_yetersiz'); continue
                L1, L10 = _a(te, 'L1'), _a(te, 'L1_0')
                koy(m, H0 + q[0] * (L1 - L10) + q[1] * ((L - L1) - (L0 - L10)), np.isfinite(L1) & np.isfinite(L10) & poz, 'L1_yok')
            elif m.startswith('TAFEL-D'):
                x = TRO[v]; r = _a(x, 'IL') / _a(x, 'IH'); Hx = _a(x, 'H')
                aa = _a(x, 'L') * r / Hx - 1; bb = (1 - r) / Hx; mm = np.isfinite(aa) & np.isfinite(bb)
                Ri = float(-np.sum(aa[mm] * bb[mm]) / np.sum(bb[mm] ** 2)) if mm.sum() >= 2 and np.sum(bb[mm] ** 2) > 0 else NAN
                P.append(dict(birim=g, model=m, q=Ri, n_egitim=int(mm.sum())))
                koy(m, Ri + (L - Ri) * IL / IH, np.full(n, np.isfinite(Ri)), 'egitim_yetersiz')
            elif m.startswith('USTEL-D'):
                q = _ustel_ogren(TRO[v]); P.append(dict(birim=g, model=m, q=q, n_egitim=len(TRO[v])))
                if q is None:
                    koy(m, np.full(n, NAN), np.zeros(n, bool), 'egitim_yetersiz'); continue
                koy(m, q[0] + (L - q[0]) * np.exp(-q[1] * (IH - IL)), np.ones(n, bool), 'girdi')
            elif m == 'LNI2':
                if 'M' not in W:
                    continue
                M, IM = _a(te, 'M'), _a(te, 'IM')
                with np.errstate(all='ignore'):
                    p = L + (M - L) * np.log(IH / IL) / np.log(IM / IL)
                koy(m, p, np.isfinite(M) & np.isfinite(IM) & (IM != IL), 'M_yok')
        for m, (p, ok, ned, ek) in T.items():
            d = te.assign(model=m, tahmin=p, cozuldu=ok, neden=ned)
            for k, val in ek.items():
                d[k] = val
            S.append(d)
    if not S:
        return pd.DataFrame(), pd.DataFrame(P)
    S = pd.concat(S, ignore_index=True)
    S['e'] = 100 * (S.tahmin / S.H - 1)
    S['bant'] = bant(S.u)
    S['dV_mV'] = 1000 * (S.tahmin - S.H) * S.IH
    return S, pd.DataFrame(P)


def birim_tablosu(x, esik=ESIK):
    """Error measures per unit."""
    rows = []
    for b, g in x.groupby('birim'):
        c = g.cozuldu.to_numpy(bool); e = g.e.to_numpy(float)
        ae = np.where(c, np.abs(e), np.inf); es = e[c]
        dv = g.dV_mV.to_numpy(float)[c] if 'dV_mV' in g else np.array([])
        rows.append(dict(birim=b, n=len(g), n_coz=int(c.sum()), mE=float(np.median(ae)),
                         mE_coz=float(np.median(np.abs(es))) if len(es) else NAN, me=float(np.median(es)) if len(es) else NAN,
                         pay_asim=float(np.mean(ae > esik)), en_eksik=float(es.min()) if len(es) else NAN,
                         en_fazla=float(es.max()) if len(es) else NAN, dV_mV=float(np.median(dv)) if len(dv) else NAN,
                         dV_mV_enb=float(dv[np.argmax(np.abs(dv))]) if len(dv) else NAN))
    return pd.DataFrame(rows)


def ozet(x, esik=ESIK):
    """E: mean over units of the median |e| in the unit; s: the same with signed errors."""
    if not len(x):
        return dict(E=NAN, E_coz=NAN, s=NAN, n_birim=0, n=0, n_coz=0, pay_asim=NAN, en_eksik=NAN, dV_mV=NAN, n_arti5=0, n_eksi5=0)
    B = birim_tablosu(x, esik)
    return dict(E=float(B.mE.mean()), E_coz=float(B.mE_coz.mean()), s=float(B.me.mean()), n_birim=int(len(B)), n=int(B.n.sum()),
                n_coz=int(B.n_coz.sum()), pay_asim=float(np.sum(B.pay_asim * B.n) / B.n.sum()), en_eksik=float(B.en_eksik.min()),
                dV_mV=float(B.dV_mV.mean()), n_arti5=int((B.me > esik).sum()), n_eksi5=int((B.me < -esik).sum()))


def kapsam(Wt, birimler, bnt, en_az=EN_AZ_CIFT):
    """Coverage: at least two pairs in the band in every unit."""
    x = Wt[~Wt.ref]; b = bant(x.u)
    n = {u: int(((x.birim == u).to_numpy() & (b == bnt)).sum()) for u in birimler}
    return dict(n=n, ok=all(v >= en_az for v in n.values()) and len(n) > 0, eksik=[u for u, v in n.items() if v < en_az])


def _basari_hukmu(o, esik, kapsam_ok):
    if not kapsam_ok:
        return SINANAMAZ
    if o['n'] == 0:
        return SINANAMAZ
    if o['n_coz'] < o['n']:
        return KARSILANMADI if o['E_coz'] > esik else HESAPLANAMADI
    return KARSILANDI if o['E'] <= esik else KARSILANMADI


def karar_I1(S, Wt, birimler, model='T1-sig', esik=ESIK):
    """Shallow-band adequacy."""
    k = kapsam(Wt, birimler, 'sig')
    x = S[(S.model == model) & (S.bant == 'sig')] if len(S) else S
    o = ozet(x, esik)
    d = dict(o, hukum=_basari_hukmu(o, esik, k['ok']), kapsam_eksik=';'.join(map(str, k['eksik'])), model=model, esik=esik)
    d['birimler'] = birim_tablosu(x, esik).to_dict('records') if len(x) else []
    return d


def karar_I2(S, Wt, birimler, model='T1-sig', esik=ESIK):
    """Adequate when shallow, inadequate when deep."""
    ks, kd = kapsam(Wt, birimler, 'sig'), kapsam(Wt, birimler, 'derin')
    xs = S[(S.model == model) & (S.bant == 'sig')]; xd = S[(S.model == model) & (S.bant == 'derin')]
    os_, od = ozet(xs, esik), ozet(xd, esik)
    d = dict(E_sig=os_['E'], E_derin=od['E'], E_derin_coz=od['E_coz'], s_derin=od['s'], n_sig=os_['n'], n_derin=od['n'],
             kapsam_eksik=';'.join(map(str, sorted(set(ks['eksik']) | set(kd['eksik'])))), model=model, esik=esik)
    if not (ks['ok'] and kd['ok']):
        d.update(hukum=SINANAMAZ, once=SINANAMAZ, derin=SINANAMAZ, yon=SINANAMAZ, n_yon=0, n_buyukluk=0, k=0)
        return d
    d['once'] = _basari_hukmu(os_, esik, True)
    if od['n_coz'] < od['n']:
        d['derin'] = KARSILANDI if od['E_coz'] > esik and _coz_kapsam(xd, birimler) else HESAPLANAMADI
    else:
        d['derin'] = KARSILANDI if od['E'] > esik else KARSILANMADI
    rows = []
    for g in birimler:
        a = xs[(xs.birim == g) & xs.cozuldu]; b = xd[(xd.birim == g) & xd.cozuldu]
        m_g = float(np.median(b.e)) if len(b) else NAN
        d_g = float(np.median(np.abs(b.e)) - np.median(np.abs(a.e))) if len(a) and len(b) else NAN
        rows.append(dict(birim=g, m_g=m_g, d_g=d_g))
    R = pd.DataFrame(rows)
    k = int(np.ceil(0.8 * len(birimler)))
    d['k'] = k
    d['n_yon'] = int(((R.m_g > esik) & (R.d_g > 0)).sum())
    d['n_buyukluk'] = int((R.d_g > 0).sum())
    d['yon'] = KARSILANDI if d['n_yon'] >= k else KARSILANMADI
    d['gruplar'] = R.to_dict('records')
    if d['once'] == KARSILANDI and d['derin'] == KARSILANDI and d['yon'] == KARSILANDI:
        d['hukum'] = KARSILANDI
    elif HESAPLANAMADI in (d['once'], d['derin']):
        d['hukum'] = HESAPLANAMADI
    elif d['once'] == KARSILANDI and d['derin'] == KARSILANDI and d['n_buyukluk'] >= k:
        d['hukum'] = KARSILANMADI + ' (yalniz buyukluk)'
    else:
        d['hukum'] = KARSILANMADI + ' (' + ', '.join(c for c in ('once', 'derin', 'yon') if d[c] != KARSILANDI) + ')'
    return d


def _coz_kapsam(x, birimler):
    return all(int(((x.birim == g) & x.cozuldu).sum()) >= EN_AZ_CIFT for g in birimler)


def karar_I3(S, Wt, model='T2-tum', esik=ESIK_I3):
    """Curved scaling in the deep band; "hukum" uses the 6% limit, "hukum_5" the 5% limit."""
    x = Wt[~Wt.ref]; b = bant(x.u)
    derin_n = x[b == 'derin'].groupby('birim').size()
    derin_birim = set(derin_n.index)
    sinanan = [g for g, nn in derin_n.items() if nn >= EN_AZ_CIFT and len(derin_birim - {g}) >= 2]
    y = S[(S.model == model) & (S.bant == 'derin') & S.birim.isin(sinanan)]
    o = ozet(y, esik)
    d = dict(o, sinanan=';'.join(map(str, sinanan)), n_sinanan=len(sinanan), model=model, esik=esik)
    d['hukum'] = _basari_hukmu(o, esik, len(sinanan) >= 2)
    d['hukum_5'] = _basari_hukmu(o, ESIK, len(sinanan) >= 2)
    return d


def karar_isaret(S, Wt, birimler, model, beklenen, esik=ESIK):
    """Error above the threshold with the expected sign in the deep band."""
    k = kapsam(Wt, birimler, 'derin')
    x = S[(S.model == model) & (S.bant == 'derin')]
    xc = x[x.cozuldu] if len(x) else x
    o = ozet(xc, esik)
    d = dict(o, model=model, beklenen=beklenen, kapsam_eksik=';'.join(map(str, k['eksik'])), n_cozulemeyen=int(len(x) - len(xc)), esik=esik)
    if not k['ok']:
        d['hukum'] = SINANAMAZ
    elif not _coz_kapsam(x, birimler):
        d['hukum'] = HESAPLANAMADI
    else:
        d['hukum'] = KARSILANDI if (o['E'] > esik and np.sign(o['s']) == beklenen and o['s'] != 0) else KARSILANMADI
    return d


def karar_I7(S, model='PAT-SOH-tum', ref='T2-tum', marj=FARK_MARJ, marj_p3=5.0):
    """Patent form against curved scaling on common pairs."""
    x = S[(S.bant == 'derin') & S.model.isin([model, ref])]
    if not len(x):
        return dict(hukum=SINANAMAZ, E_PAT=NAN, E_T2=NAN, s_PAT=NAN, n_birim=0, model=model)
    piv = x.pivot_table(index=['hucre', 'kontrol_sira'], columns='model', values='cozuldu', aggfunc='first')
    if model not in piv or ref not in piv:
        return dict(hukum=SINANAMAZ, E_PAT=NAN, E_T2=NAN, s_PAT=NAN, n_birim=0, model=model)
    ortak = piv[(piv[model] == True) & (piv[ref] == True)].index
    key = pd.MultiIndex.from_frame(x[['hucre', 'kontrol_sira']])
    y = x[key.isin(ortak)]
    nb = y[y.model == ref].groupby('birim').size()
    birim_ok = list(nb[nb >= EN_AZ_CIFT].index)
    y = y[y.birim.isin(birim_ok)]
    op, ot = ozet(y[y.model == model]), ozet(y[y.model == ref])
    d = dict(E_PAT=op['E'], E_T2=ot['E'], s_PAT=op['s'], n_birim=len(birim_ok), model=model,
             kapsam_PAT=float(np.mean(x[x.model == model].cozuldu)) if (x.model == model).any() else NAN)
    if len(birim_ok) < 2:
        d['hukum'] = SINANAMAZ; d['hukum_p3_5'] = SINANAMAZ
        return d
    fark = op['E'] - ot['E']; d['fark'] = fark
    d['hukum'] = KARSILANDI if (fark >= marj and op['s'] > 0) else KARSILANMADI
    d['hukum_p3_5'] = KARSILANDI if (fark >= marj_p3 and op['s'] > 0) else KARSILANMADI
    return d


def gecis_hucre(S, model='T1-sig', esik=ESIK):
    """Sustained exceedance per cell: two consecutive check-ups with |e| above the threshold."""
    x = S[S.model == model].sort_values(['hucre', 'kontrol_sira'])
    rows = []
    for h, g in x.groupby('hucre'):
        u = g.u.to_numpy(float); e = g.e.to_numpy(float); c = g.cozuldu.to_numpy(bool)
        ks = g.kontrol_sira.to_numpy(float)
        d = dict(hucre=h, birim=g.birim.iloc[0], n=len(g), u_ters=bool(np.any(np.diff(u) < 0)))
        if not c.all():
            d.update(sinif=HESAPLANAMADI); rows.append(d); continue
        asim = np.abs(e) > esik
        ardisik = np.diff(ks) == 1
        bas = next((k for k in range(len(asim) - 1) if asim[k] and asim[k + 1] and ardisik[k]), None)
        bosluklu = any(asim[k] and asim[k + 1] and not ardisik[k] for k in range(len(asim) - 1))
        d['yeniden_kabul'] = int(np.sum(asim[:-1] & ~asim[1:]))
        sinir = bas if bas is not None else len(asim)
        d['teyitsiz'] = int(sum(1 for k in range(min(sinir, len(asim) - 1)) if asim[k] and not asim[k + 1]))
        if bas is not None:
            onceki = [k for k in range(bas) if not asim[k]]
            u_on = u[bas]; u_prev = u[onceki[-1]] if onceki else 0.0
            d.update(baslangic_kontrol=g.kontrol_sira.iloc[bas], u_baslangic=u_on,
                     son_kabul_kontrol=g.kontrol_sira.iloc[onceki[-1]] if onceki else None, u_son_kabul=u_prev if onceki else NAN)
            if u_on < ORTA_ALT:
                d['sinif'] = 'erken'
            elif u_prev >= DERIN_ALT:
                d['sinif'] = 'gec'
            elif u_prev >= ORTA_ALT and u_on < DERIN_ALT:
                d['sinif'] = 'bantta'
            else:
                d['sinif'] = 'belirsiz'
        else:
            kabul = ~asim
            d.update(baslangic_kontrol=None, u_baslangic=NAN,
                     son_kabul_kontrol=g.kontrol_sira.iloc[np.flatnonzero(kabul)[-1]] if kabul.any() else None,
                     u_son_kabul=float(u[np.flatnonzero(kabul)[-1]]) if kabul.any() else NAN)
            if np.any(kabul & (u >= DERIN_ALT)):
                d['sinif'] = 'gec'
            elif bosluklu:
                d['sinif'] = 'sureklilik_bilinmiyor'
            elif asim[-1]:
                d['sinif'] = 'teyitsiz_son'
            else:
                d['sinif'] = 'sagdan_sansurlu'
        rows.append(d)
    return pd.DataFrame(rows)


KESIN_DIS = ('erken', 'gec')


def gecis_grup(Hc, birimler):
    """Class per group and group rule."""
    out = []
    for g in birimler:
        s = Hc[Hc.birim == g].sinif.unique() if len(Hc) else []
        out.append(dict(birim=g, sinif=s[0] if len(s) == 1 else ('belirsiz' if len(s) else 'veri_yok'), hucre_siniflari=';'.join(map(str, s))))
    G = pd.DataFrame(out)
    k = int(np.ceil(0.8 * len(birimler)))
    nb = int((G.sinif == 'bantta').sum()); nd = int(G.sinif.isin(KESIN_DIS).sum())
    h = 'desteklenir' if nb >= k else ('reddedilir' if nd >= 2 else 'kararsiz')
    return G, dict(hukum=h, n_bantta=nb, n_kesin_disarida=nd, k=k)


def ornek_ici_fark(S, Wt, model='T2-tum', u_alt=SIG_ALT, n_min=4):
    """Error from other units against the error of a fit to the own records."""
    rows = []
    x = Wt[~Wt.ref & (Wt.u >= u_alt) & np.isfinite(Wt.v) & np.isfinite(Wt.u)]
    s = S[S.model == model].set_index(['hucre', 'kontrol_sira'])
    for g, w in x.groupby('birim'):
        d = dict(birim=g, n=len(w), E_dis=NAN, E_kendi=NAN, fark=NAN)
        if len(w) >= n_min:
            a, b = _ab(w.u, w.v)
            if np.isfinite(a):
                e_k = 100 * (np.exp(a * w.u + b * w.u ** 2 - w.v) - 1)
                e_d = s.reindex(list(zip(w.hucre, w.kontrol_sira))).e.to_numpy(float) if len(s) else np.full(len(w), NAN)
                ok = np.isfinite(e_d)
                if ok.any():
                    d.update(E_dis=float(np.median(np.abs(e_d[ok]))), E_kendi=float(np.median(np.abs(e_k.to_numpy(float)[ok]))),
                             n_ortak=int(ok.sum()))
                    d['fark'] = d['E_dis'] - d['E_kendi']
        rows.append(d)
    return pd.DataFrame(rows)


def karsilastir(S, ref='T1-sig', bantlar=('sig', 'orta', 'derin')):
    """Every rule against the main rule on common pairs."""
    rows = []
    for bnt in bantlar:
        x = S[S.bant == bnt]
        if not len(x):
            continue
        r = x[x.model == ref].set_index(['hucre', 'kontrol_sira'])
        for m, g in x.groupby('model'):
            gi = g.set_index(['hucre', 'kontrol_sira'])
            ortak = gi.index[gi.cozuldu.to_numpy(bool)].intersection(r.index[r.cozuldu.to_numpy(bool)]) if len(r) else gi.index[gi.cozuldu.to_numpy(bool)]
            gm = gi.loc[ortak].reset_index(); rm = r.loc[ortak].reset_index() if len(r) else gm
            om, orf = ozet(gm), ozet(rm)
            Bm = birim_tablosu(gm) if len(gm) else pd.DataFrame(columns=['birim', 'mE']); Br = birim_tablosu(rm) if len(rm) else Bm
            fark = Bm.set_index('birim').mE - Br.set_index('birim').mE if len(Bm) else pd.Series(dtype=float)
            rows.append(dict(bant=bnt, model=m, kapsam=float(g.cozuldu.mean()), n_ortak=len(ortak), E=om['E'], s=om['s'],
                             E_ref=orf['E'], fark_E=om['E'] - orf['E'], birim_fark=' '.join('%s:%+.2f' % (k, v) for k, v in fark.items()),
                             en_eksik=om['en_eksik'], pay_asim=om['pay_asim'], dV_mV=om['dV_mV'], n_arti5=om['n_arti5'], n_eksi5=om['n_eksi5']))
    return pd.DataFrame(rows)
