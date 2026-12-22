"""Definition of the pulse resistance at a fixed time after the start of the pulse (article, section S3).

Voltage at time tau: linear interpolation between the bracketing samples. Denominator: measured current step
|I_pl - I_pre|, with I_pl the median current in [0.8 tau, tau]. A value is produced only if the current stays within 5% of
the programmed current and there is no gap in the record.
"""
import numpy as np

NAN = float('nan')
TOL_AKIM = 0.05
PENCERE = 0.2
RAMPA_ORAN = 0.1
TEK_ORNEK_TOL = 0.2
ESIT_TOL = 1e-6


def olagan_adim(tp):
    """Median sampling interval."""
    d = np.diff(np.unique(np.asarray(tp, float)))
    d = d[d > 0]
    return float(np.median(d)) if len(d) else NAN


def zaman_destegi(tp, tau, dt_olagan=None):
    """Samples that support the time tau: exact sample, bracketing pair, or the reason why there is none."""
    tp = np.asarray(tp, float)
    if len(tp) == 0:
        return dict(durum='sure_yetersiz', a=-1, b=-1)
    dt = olagan_adim(tp) if dt_olagan is None else dt_olagan
    j = np.flatnonzero(np.abs(tp - tau) <= ESIT_TOL)
    if len(j):
        return dict(durum='tam_ornek', a=int(j[0]), b=int(j[0]))
    if tau > tp[-1]:
        return dict(durum='sure_yetersiz', a=-1, b=-1)
    if tau < tp[0]:
        return dict(durum='ilk_ornekten_once', a=-1, b=0)
    b = int(np.searchsorted(tp, tau, side='right'))
    a = b - 1
    if np.isfinite(dt) and (tp[b] - tp[a]) > 2.0 * dt + ESIT_TOL:
        return dict(durum='veri_boslugu', a=a, b=b)
    return dict(durum='ara', a=a, b=b)


def plato(tp, Ip, tau, I_istek, I_pre=0.0, dt_olagan=None):
    """Plateau current, flags and completeness of a pulse; uses time and current only. A single sample within 0.2 s of tau is accepted ("ilk_ornek", first sample)."""
    tp = np.asarray(tp, float); Ip = np.asarray(Ip, float)
    out = dict(I_pl=NAN, payda=NAN, plato_ok=0, kural='', t_deger=NAN, t90=NAN, rampa=0, bayraklar=[], tam=0, zaman='')
    if not np.isfinite(I_istek) or I_istek == 0:
        out['bayraklar'].append('istek_yok'); return out
    hedef = 0.9 * abs(I_istek - I_pre)
    k = np.flatnonzero(np.abs(Ip - I_pre) >= hedef - 1e-12)
    out['t90'] = float(tp[k[0]]) if len(k) else NAN
    out['rampa'] = int((not len(k)) or out['t90'] > RAMPA_ORAN * tau + ESIT_TOL)
    z = zaman_destegi(tp, tau, dt_olagan)
    out['zaman'] = z['durum']
    lo = (1 - PENCERE) * tau
    w = (tp >= lo - ESIT_TOL) & (tp <= tau + ESIT_TOL)
    if z['durum'] == 'ara':
        w[z['a']] = True; w[z['b']] = True
    n_w = len(np.unique(tp[w]))
    if n_w < 2:
        if len(tp) and abs(tp[0] - tau) <= TEK_ORNEK_TOL and np.sum(tp <= tau + TEK_ORNEK_TOL) <= 1:
            i0 = Ip[0]
            if np.sign(i0) != np.sign(I_istek):
                out['bayraklar'].append('yon_hatali'); return out
            if abs(i0 - I_istek) > TOL_AKIM * abs(I_istek):
                out['bayraklar'].append('akim_sinirli' if abs(i0) < abs(I_istek) else 'akim_sapmasi'); return out
            out.update(I_pl=float(i0), payda=float(abs(i0 - I_pre)), plato_ok=0, kural='ilk_ornek', t_deger=float(tp[0]), tam=1)
            return out
        if z['durum'] in ('sure_yetersiz', 'veri_boslugu'):
            out['bayraklar'].append(z['durum'])
        out['bayraklar'].append('plato_az_ornek'); return out
    if z['durum'] in ('sure_yetersiz', 'veri_boslugu', 'ilk_ornekten_once'):
        out['bayraklar'].append(z['durum'] if z['durum'] != 'ilk_ornekten_once' else 'sure_yetersiz')
    Iw = Ip[w]
    if np.any(np.sign(Iw) != np.sign(I_istek)):
        out['bayraklar'].append('yon_hatali')
    if np.any(np.abs(Iw) < (1 - TOL_AKIM) * abs(I_istek)):
        out['bayraklar'].append('akim_sinirli')
    if np.any(np.abs(Iw) > (1 + TOL_AKIM) * abs(I_istek)):
        out['bayraklar'].append('akim_sapmasi')
    out['I_pl'] = float(np.median(Iw)); out['payda'] = float(abs(out['I_pl'] - I_pre))
    ok = not any(b in out['bayraklar'] for b in ('yon_hatali', 'akim_sinirli', 'akim_sapmasi'))
    out['plato_ok'] = int(ok); out['kural'] = 'plato'
    out['tam'] = int(ok and z['durum'] in ('tam_ornek', 'ara'))
    return out


def direnc_tau(tp, Vp, Ip, tau, I_istek, I_pre, V0, isaret, egim=NAN, dt_olagan=None):
    """Resistance (ohm) at time tau with the constant (V0) and the sloped (egim) voltage baseline."""
    p = plato(tp, Ip, tau, I_istek, I_pre, dt_olagan)
    out = dict(R_V0=NAN, R_egim=NAN, t=NAN, kural=p['kural'], tam=p['tam'], bayraklar=p['bayraklar'], I_pl=p['I_pl'],
               t90=p['t90'], rampa=p['rampa'])
    if not p['tam'] or not np.isfinite(V0) or not (p['payda'] > 0):
        return out
    tp = np.asarray(tp, float); Vp = np.asarray(Vp, float)
    if p['kural'] == 'ilk_ornek':
        v, tt = float(Vp[0]), p['t_deger']
    else:
        z = zaman_destegi(tp, tau, dt_olagan)
        if z['durum'] == 'tam_ornek':
            v = float(Vp[z['a']])
        else:
            a, b = z['a'], z['b']
            v = float(Vp[a] + (Vp[b] - Vp[a]) * (tau - tp[a]) / (tp[b] - tp[a]))
        tt = float(tau)
    if not np.isfinite(v):
        out['bayraklar'] = out['bayraklar'] + ['gerilim_yok']; out['tam'] = 0
        return out
    out['R_V0'] = isaret * (V0 - v) / p['payda']
    if np.isfinite(egim):
        out['R_egim'] = isaret * (V0 + egim * tt - v) / p['payda']
    out['t'] = tt
    return out
