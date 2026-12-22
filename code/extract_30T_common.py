"""Functions shared by extract_30T.py and extract_second_30T.py.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pulse
TAULAR = (1.0, 10.0)
NAN = float('nan')


def egim_tabani(t, V, i_din0, i_on, din_s, tol=0.5):
    """Voltage slope of the rest before the pulse."""
    W = min(60.0, din_s - 1.0) if np.isfinite(din_s) else NAN
    if not np.isfinite(W) or W < 8.0:
        return NAN, W, 0
    tt = t[i_din0:i_on + 1]
    vv = V[i_din0:i_on + 1]
    m = (tt >= t[i_on] - W - tol) & np.isfinite(vv)
    if m.sum() < 2:
        return NAN, 0.0, int(m.sum())
    kap = float(t[i_on] - tt[m].min())
    if kap < 8.0:
        return NAN, kap, int(m.sum())
    p = np.polyfit(tt[m] - t[i_on], vv[m], 1)
    return float(p[0]), kap, int(m.sum())


def _plato_sutun(p, tau, ad, out):
    out[f'tam_{ad}'] = int(p['tam'])
    out[f'kural_{ad}'] = p['kural']
    out[f'bayrak_{ad}'] = ';'.join(p['bayraklar'])
    out[f'I_pl_{ad}'] = p['I_pl']
    out[f'rampa_{ad}'] = int(p['rampa'])
    out[f'zaman_{ad}'] = p['zaman']
    out[f't_deger_{ad}'] = p['t_deger'] if p['kural'] == 'ilk_ornek' else (float(tau) if p['tam'] else NAN)
    out['t90'] = p['t90']


def darbe_tau(t, I, V, i0, i_a, i_b, I_istek, isaret, egim, V_ok, dt_olagan=None):
    """1 s and 10 s resistances (mohm) and flags of one pulse."""
    tp = t[i_a:i_b + 1] - t[i0]
    Ip = I[i_a:i_b + 1]
    I_pre = float(I[i0])
    out = dict(I_pre_A=I_pre)
    for tau in TAULAR:
        ad = f'{int(tau)}s'
        p = pulse.plato(tp, Ip, tau, I_istek, I_pre, dt_olagan)
        _plato_sutun(p, tau, ad, out)
        out[f'R_{ad}_V0'] = NAN; out[f'R_{ad}_egim'] = NAN; out[f't_{ad}'] = NAN
        if V_ok:
            d = pulse.direnc_tau(tp, V[i_a:i_b + 1], Ip, tau, I_istek, I_pre, float(V[i0]), isaret, egim, dt_olagan)
            out[f'R_{ad}_V0'] = 1000.0 * d['R_V0']
            out[f'R_{ad}_egim'] = 1000.0 * d['R_egim']
            out[f't_{ad}'] = d['t']
            if 'gerilim_yok' in d['bayraklar']:
                out[f'bayrak_{ad}'] = ';'.join(d['bayraklar']); out[f'tam_{ad}'] = 0
    return out


def R_off_tau(t, I, V, j_bas, j_son, k0, k1, I_istek_yuk, V_ok, dt_olagan=None):
    """Recovery resistance after the interruption of a small load: voltage recovery divided by the interrupted current."""
    t0 = float(t[j_son])
    I_son = float(I[j_son]); I_din = float(I[k0])
    tp = t[k0:k1 + 1] - t0
    Ib = I[k0:k1 + 1] - I_son
    istek = -float(I_istek_yuk) if np.isfinite(I_istek_yuk) else NAN
    payda = abs(I_son - I_din)
    out = dict(I_pre_A=I_son, I_son_yuk_A=I_son, I_dinlenme_A=I_din, payda_A=payda, t_ilk_dinlenme_s=float(tp[0]) if len(tp) else NAN)
    Vb = NAN; n_uyum = 0
    if V_ok:
        ts = t[j_bas:j_son + 1]; vs = V[j_bas:j_son + 1]
        m = (ts >= t0 - 10.0 - 1e-9) & np.isfinite(vs)
        n_uyum = int(m.sum())
        if n_uyum >= 3 and np.ptp(ts[m]) > 0:
            Vb = float(np.polyval(np.polyfit(ts[m] - t0, vs[m], 1), 0.0))
    out['n_off_uyum'] = n_uyum if V_ok else NAN
    for tau in TAULAR:
        ad = f'{int(tau)}s'
        p = pulse.plato(tp, Ib, tau, istek, 0.0, dt_olagan)
        _plato_sutun(p, tau, ad, out)
        out[f'R_{ad}_V0'] = NAN; out[f'R_{ad}_egim'] = NAN; out[f't_{ad}'] = NAN
        if V_ok and payda > 0:
            Vr = V[k0:k1 + 1]
            da = pulse.direnc_tau(tp, Vr, Ib, tau, istek, 0.0, float(V[j_son]), -1.0, NAN, dt_olagan)
            if np.isfinite(da['R_V0']):
                out[f'R_{ad}_V0'] = 1000.0 * da['R_V0'] * abs(p['payda']) / payda
                out[f't_{ad}'] = da['t']
                if np.isfinite(Vb):
                    db = pulse.direnc_tau(tp, Vr, Ib, tau, istek, 0.0, Vb, -1.0, NAN, dt_olagan)
                    out[f'R_{ad}_egim'] = 1000.0 * db['R_V0'] * abs(p['payda']) / payda
            elif 'gerilim_yok' in da['bayraklar']:
                out[f'bayrak_{ad}'] = ';'.join(da['bayraklar']); out[f'tam_{ad}'] = 0
    return out


def kosular(maske):
    """Index ranges of consecutive True values."""
    d = np.diff(np.concatenate(([0], maske.astype(int), [0])))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def T_once(t, T, i_on, i_din0, gecersiz=(-30.0, 80.0)):
    """Mean cell temperature in the last 10 s before the pulse."""
    tt = t[i_din0:i_on + 1]
    TT = T[i_din0:i_on + 1]
    m = (tt >= t[i_on] - 10.0 - 1e-9) & np.isfinite(TT)
    if m.any():
        x = float(np.mean(TT[m]))
    else:
        x = float(T[i_on]) if np.isfinite(T[i_on]) else NAN
    if np.isfinite(x) and not (gecersiz[0] <= x <= gecersiz[1]):
        return NAN, 1
    return x, 0


def darbe_ozeti(t, I, i_on, i_a, i_b):
    """Median current, duration and number of samples of one pulse."""
    tp = t[i_a:i_b + 1] - t[i_on]
    Ia = np.abs(I[i_a:i_b + 1])
    return dict(I_med_A=float(np.median(Ia)), sure_s=float(tp[-1]), n_ornek=int(len(Ia)), t_ilk_ornek=float(tp[0]))
