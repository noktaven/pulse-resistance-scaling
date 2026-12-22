"""Butler-Volmer type resistance, its fit to the fresh multi-current resistances, ageing bands and the noise measure.

R(I) = Rw + a V / I * asinh(I / (2 I0)), V = 2RT/F.
"""
import numpy as np
from scipy.optimize import minimize_scalar

R_GAS = 8.314462618
F_C = 96485.33212


def vt2(TK):
    """2RT/F (V)."""
    return 2 * R_GAS * np.asarray(TK, float) / F_C


VT2 = float(vt2(298.15))


def asinh_ks(k, z):
    """asinh(k sinh z) without overflow."""
    k = np.asarray(k, float); z = np.asarray(z, float)
    zc = np.minimum(z, 30.0)
    d = np.arcsinh(k * np.sinh(zc))
    return np.where(z > 30.0, np.log(k) + z, d)


def tahmin_L(Rw, L, IL, IH, a, vL, vH):
    """High-current resistance from an aged low-current resistance L; I0 is eliminated."""
    Rw = np.asarray(Rw, float); L = np.asarray(L, float)
    c = L - Rw
    ok = np.isfinite(c) & (c > 0)
    z = np.where(ok, c * np.asarray(IL, float) / (np.asarray(a, float) * np.asarray(vL, float)), 1.0)
    p = Rw + np.asarray(a, float) * np.asarray(vH, float) / np.asarray(IH, float) * asinh_ks(np.asarray(IH, float) / np.asarray(IL, float), z)
    return p, ok


LG = np.linspace(np.log(1e-4), np.log(1e4), 4001)
LA = np.linspace(np.log(0.1), np.log(30.0), 121)
ALAR = [round(float(np.exp(la)), 10) for la in LA]


def taze_uyum(I, R, a=1.0, v=VT2):
    """Fit of Rw >= 0 and I0 to fresh resistances at several currents, relative least squares."""
    I = np.asarray(I, float); R = np.asarray(R, float); v = np.broadcast_to(np.asarray(v, float), I.shape)
    C = a * v / I * np.arcsinh(I / (2 * np.exp(LG)[:, None]))
    w = 1.0 / R ** 2
    Rw = np.maximum(np.sum((R - C) * w, axis=-1) / np.sum(w), 0.0)
    K = np.sum(((Rw[..., None] + C) / R - 1) ** 2, axis=-1)
    j = int(np.argmin(K))

    def f(lg):
        c = a * v / I * np.arcsinh(I / (2 * np.exp(lg)))
        rw = max(float(np.sum((R - c) / R ** 2) / np.sum(1 / R ** 2)), 0.0)
        return float(np.sum(((rw + c) / R - 1) ** 2))
    lo = LG[max(j - 1, 0)]; hi = LG[min(j + 1, len(LG) - 1)]
    r = minimize_scalar(f, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-10))
    lg = float(r.x) if r.fun <= K[j] else float(LG[j])
    c = a * v / I * np.arcsinh(I / (2 * np.exp(lg)))
    rw = max(float(np.sum((R - c) / R ** 2) / np.sum(1 / R ** 2)), 0.0)
    k = float(np.sum(((rw + c) / R - 1) ** 2))
    return dict(Rw=rw, I0=float(np.exp(lg)), a=float(a), kayip=k, rms_yuzde=100 * np.sqrt(k / len(R)),
                sinirda=bool(j in (0, len(LG) - 1)))


BANT_KARAR = [(0.2, 0.6, 'sig'), (0.6, 0.8, 'orta'), (0.8, np.inf, 'derin')]


def bant(u, tablo=BANT_KARAR):
    u = np.asarray(u, float); out = np.full(u.shape, '', dtype=object)
    for lo, hi, ad in tablo:
        out[(u >= lo) & (u < hi)] = ad
    return out


def gurultu(seri):
    """Noise of ln R from second differences over consecutive check-ups (section S6)."""
    d = []
    for x in seri.values():
        x = np.log(np.asarray(x, float)); x = x[np.isfinite(x)]
        if len(x) >= 3:
            d.extend(list(x[1:-1] - 0.5 * (x[:-2] + x[2:])))
    d = np.abs(np.asarray(d))
    if len(d) == 0:
        return float('nan'), 0
    return float(1.4826 * np.median(d) / np.sqrt(1.5)), len(d)


def gurultu_tabani(sL, sH):
    """Noise scale G in % (section S6)."""
    return float(100 * 0.6745 * np.sqrt(2 * sL ** 2 + 2 * sH ** 2))


def esik(G1):
    """Noise-based threshold in %."""
    return float(max(5.0, 2.0 * G1))
