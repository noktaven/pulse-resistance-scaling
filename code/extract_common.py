"""Functions shared by extract_kokam.py and extract_a123.py: reading, pulse detection, one table row per pulse.
"""
import os
import csv
import zlib
import numpy as np
import pulse

ESIK_DINLENME_A = 0.02
TAULAR = ((1.0, "1s"), (10.0, "10s"))
DARBE_EN_UZUN_S = 30.0
ZAMAN_TOL = 1e-6

R_SUTUNLARI = ["R_1s_V0", "R_10s_V0", "R_1s_egim", "R_10s_egim"]
SUTUNLAR = (["parca", "hucre", "birim", "kontrol", "kontrol_sira", "dosya", "yon", "I_nom_A", "I_istek_A", "I_pre_A",
             "I_med_A", "C_orani", "buyuk", "sira_soc", "darbe_sira", "Ah_bos", "kap_Ah", "kap_kaynak", "soc_kesir",
             "dinlenme_once_s", "onceki_adim_I", "T_on", "sure_s", "t0_s", "t90"]
            + [f"{c}_{ad}" for _, ad in TAULAR for c in ("tam", "kural", "bayrak", "I_pl", "rampa")]
            + R_SUTUNLARI + ["t_1s", "t_10s"])
AKIM_BAYRAKLARI = ("akim_sinirli", "akim_sapmasi", "yon_hatali")


_manifest = {}


def manifest_satiri(yol):
    """Entry of a downloaded file in the manifest.csv written by download.py."""
    kl, ad = os.path.split(os.path.abspath(yol))
    if kl not in _manifest:
        with open(os.path.join(kl, "manifest.csv"), encoding="utf-8") as f:
            _manifest[kl] = {r["dosya"]: r for r in csv.DictReader(f)}
    return _manifest[kl][ad]


def uye_ac(yol):
    """Decompresses a zip member stored by download.py and checks its CRC."""
    r = manifest_satiri(yol)
    with open(yol, "rb") as f:
        b = f.read()
    if r["yontem"] == "8":
        a = zlib.decompress(b, -15)
    elif r["yontem"] == "9":
        import inflate64
        a = inflate64.Inflater().inflate(b)
    elif r["yontem"] == "0":
        a = b
    else:
        raise ValueError(f"bilinmeyen yontem {r['yontem']}")
    if len(a) != int(r["usize"]) or (zlib.crc32(a) & 0xFFFFFFFF) != int(r["crc"]):
        raise ValueError(f"CRC/boyut tutmadi: {yol}")
    return a, r["uye"]


def metin_oku(yol, kodlama):
    """Text of a file and its name inside the zip archive (None for a plain file)."""
    if yol.lower().endswith(".uye"):
        a, uye = uye_ac(yol)
        return a.decode(kodlama, errors="replace"), uye
    with open(yol, "rb") as f:
        return f.read().decode(kodlama, errors="replace"), None


class Ayar:
    def __init__(self, ad, esik_buyuk, anma_Ah, nominal, soc_adim_min_ah, soc_adim_min_dinl=0.0,
                 istek=None):
        self.ad = ad
        self.esik_buyuk = esik_buyuk
        self.anma_Ah = anma_Ah
        self.nominal = nominal
        self.soc_adim_min_ah = soc_adim_min_ah
        self.soc_adim_min_dinl = soc_adim_min_dinl
        self.istek = istek


def yapi_cikar(t, I, anahtar, ayar):
    """Splits the current record into runs, marks pulses and SOC steps. Returns the runs and the integrated charge."""
    n = len(t)
    nz = np.abs(np.nan_to_num(I, nan=0.0)) >= ESIK_DINLENME_A
    deg = np.r_[True, (nz[1:] != nz[:-1]) | (nz[1:] & (anahtar[1:] != anahtar[:-1]))]
    bas = np.flatnonzero(deg)
    son = np.r_[bas[1:] - 1, n - 1]
    dt = np.r_[0.0, np.diff(t)]
    q = np.cumsum(np.nan_to_num(I) * dt) / 3600.0
    kos = []
    rest_bas = 0 if not nz[0] else None
    onceki = None
    for a, e in zip(bas, son):
        if not nz[a]:
            if rest_bas is None:
                rest_bas = a
            continue
        if a > 0 and not nz[a - 1]:
            i_on = a - 1
            t_prev = t[rest_bas - 1] if rest_bas > 0 else t[rest_bas]
            dinl = t[i_on] - t_prev
            r_bas = rest_bas
        else:
            i_on, dinl, r_bas = -1, 0.0, -1
        seg = I[a:e + 1]
        r = dict(a=int(a), e=int(e), i_on=int(i_on), r_bas=int(r_bas), dinl=float(dinl),
                 anahtar=anahtar[a], I_med=float(np.median(seg)), maxabs=float(np.max(np.abs(seg))),
                 t_on=float(t[i_on]) if i_on >= 0 else np.nan,
                 t_bas=float(t[i_on]) if i_on >= 0 else float(t[a]), t_son=float(t[e]),
                 dAh=float(q[e] - q[a - 1]) if a > 0 else float(q[e]), onceki=onceki)
        r["sure"] = r["t_son"] - r["t_on"] if i_on >= 0 else np.nan
        kos.append(r)
        onceki = r
        rest_bas = None
    grup = {}
    for r in kos:
        grup.setdefault(r["anahtar"], []).append(r)
    harita = {}
    for k, rs in grup.items():
        mm = float(np.median([r["I_med"] for r in rs]))
        mx = float(max(r["maxabs"] for r in rs))
        sm = float(np.median([r["t_son"] - r["t_bas"] for r in rs]))
        yon = "bosalma" if mm < 0 else "sarj"
        darbe = sm <= DARBE_EN_UZUN_S and abs(mm) >= 0.9
        buyuk = mx >= ayar.esik_buyuk
        I_nom = ayar.nominal(yon, abs(mm), mx) if darbe else np.nan
        harita[k] = dict(yon=yon, darbe=darbe, buyuk=buyuk, I_nom=I_nom, med=mm, maxabs=mx, n=len(rs))
    for r in kos:
        h = harita[r["anahtar"]]
        r["buyuk"] = bool(h["buyuk"] or r["maxabs"] >= ayar.esik_buyuk)
        r["darbe"] = bool(h["darbe"] or (r["buyuk"] and r["t_son"] - r["t_bas"] <= DARBE_EN_UZUN_S))
        r["yon"] = h["yon"] if h["darbe"] else ("bosalma" if r["I_med"] < 0 else "sarj")
        r["I_nom"] = h["I_nom"]
        r["soc_adimi"] = bool((not r["darbe"]) and (not r["buyuk"]) and r["I_med"] < 0
                              and r["dAh"] <= -ayar.soc_adim_min_ah and r["dinl"] >= ayar.soc_adim_min_dinl)
    return kos, q


def yuk_ornekleri(t, V, I, r):
    a, e = r["a"], r["e"]
    _, ui = np.unique(t[a:e + 1], return_index=True)
    idx = a + ui
    t0 = t[r["i_on"]]
    return t[idx] - t0, V[idx], I[idx]


def egim_hesapla(t, V, r):
    """Voltage slope of the rest before the pulse (last min(60 s, rest - 1 s))."""
    i_on = r["i_on"]
    t_on = t[i_on]
    w = min(60.0, r["dinl"] - 1.0)
    if w >= 8.0 and r["r_bas"] >= 0:
        j = np.arange(r["r_bas"], i_on + 1)
        j = j[t[j] >= t_on - w - ZAMAN_TOL]
        tv, vv = t[j], V[j]
        if len(j) >= 3 and not np.any(np.isnan(vv)) and np.ptp(tv) > 0:
            return float(np.polyfit(tv - t_on, vv, 1)[0])
    return np.nan


def darbe_degerleri(t, V, I, r, I_istek):
    """1 s and 10 s resistances (mohm) and flags of one pulse."""
    out = {}
    if r["i_on"] < 0:
        for _, ad in TAULAR:
            out.update({f"tam_{ad}": 0, f"kural_{ad}": "", f"bayrak_{ad}": "dinlenme_yok", f"I_pl_{ad}": np.nan,
                        f"rampa_{ad}": np.nan, f"R_{ad}_V0": np.nan, f"R_{ad}_egim": np.nan, f"t_{ad}": np.nan})
        out.update(I_pre_A=np.nan, t0_s=np.nan, t90=np.nan)
        return out
    t0 = float(t[r["i_on"]])
    I_pre = float(I[r["i_on"]])
    tp, Vp, Ip = yuk_ornekleri(t, V, I, r)
    isaret = 1.0 if r["yon"] == "bosalma" else -1.0
    V0 = float(V[r["i_on"]])
    eg = egim_hesapla(t, V, r)
    out.update(I_pre_A=I_pre, t0_s=t0)
    for tau, ad in TAULAR:
        R_V0 = R_eg = t_abs = np.nan
        d = pulse.direnc_tau(tp, Vp, Ip, tau, I_istek, I_pre, V0, isaret, eg)
        bay = list(d["bayraklar"])
        tam = int(d["tam"])
        if tam and not np.isfinite(d["R_V0"]):
            bay.append("gerilim_yok")
            tam = 0
        if tam:
            R_V0, R_eg, t_abs = 1000.0 * d["R_V0"], 1000.0 * d["R_egim"], t0 + d["t"]
        I_pl = d["I_pl"]
        if d["rampa"]:
            bay.append("rampa")
        bay = list(dict.fromkeys(bay))
        if r["buyuk"] and any(b in bay for b in AKIM_BAYRAKLARI):
            I_pl = np.nan
        out.update({f"tam_{ad}": tam, f"kural_{ad}": d["kural"], f"bayrak_{ad}": ";".join(bay), f"I_pl_{ad}": I_pl,
                    f"rampa_{ad}": int(d["rampa"]), f"R_{ad}_V0": R_V0, f"R_{ad}_egim": R_eg, f"t_{ad}": t_abs})
        out["t90"] = d["t90"]
    return out


def satirlar(t, V, I, T, Ah, kos, ayar, ref_i, kap_Ah, meta):
    """One table row per pulse."""
    soc_bitisler = sorted(r["t_son"] for r in kos if r["soc_adimi"])
    darbeler = [r for r in kos if r["darbe"]]
    sayac = [int(np.searchsorted(soc_bitisler, r["t_bas"], side="right")) for r in darbeler]
    sira_harita = {v: i + 1 for i, v in enumerate(sorted(set(sayac)))}
    blok_say = {}
    out = []
    for r, s in zip(darbeler, sayac):
        blok_say[s] = blok_say.get(s, 0) + 1
        i_ref = r["i_on"] if r["i_on"] >= 0 else r["a"]
        Ah_bos = float(Ah[ref_i] - Ah[i_ref])
        T_on = np.nan
        if T is not None and r["i_on"] >= 0:
            j = (t >= r["t_on"] - 10.0 - ZAMAN_TOL) & (t <= r["t_on"] + ZAMAN_TOL)
            j[r["a"]:] = False
            if np.any(j) and not np.any(np.isnan(T[j])):
                T_on = float(np.mean(T[j]))
        on = r["onceki"]
        onceki_I = np.nan
        if on is not None and not (on["buyuk"] and not akim_korunmus(t, I, on)):
            onceki_I = on["I_med"]
        I_med = np.nan if r["buyuk"] and not akim_korunmus(t, I, r) else r["I_med"]
        I_istek = ayar.istek(r)
        satir = dict(meta)
        satir.update(yon=r["yon"], I_nom_A=r["I_nom"], I_istek_A=I_istek, I_med_A=I_med,
                     C_orani=r["I_nom"] / ayar.anma_Ah if not np.isnan(r["I_nom"]) else np.nan,
                     buyuk=int(r["buyuk"]), sira_soc=sira_harita[s], darbe_sira=blok_say[s], Ah_bos=Ah_bos,
                     kap_Ah=kap_Ah, soc_kesir=(1.0 - Ah_bos / kap_Ah) if kap_Ah and not np.isnan(kap_Ah) else np.nan,
                     dinlenme_once_s=r["dinl"], onceki_adim_I=onceki_I, T_on=T_on, sure_s=r["sure"])
        satir.update(darbe_degerleri(t, V, I, r, I_istek))
        out.append(satir)
    return out


def girdi_dosyalari(klasor, uygun):
    """Files listed in manifest.csv whose archive name satisfies uygun()."""
    with open(os.path.join(klasor, "manifest.csv"), encoding="utf-8") as f:
        return [os.path.join(klasor, r["dosya"]) for r in csv.DictReader(f)
                if r.get("durum", "tamam") == "tamam" and uygun(r["uye"])]


def tam_dolu_ornegi(kos):
    """Index of the end of the initial charge: zero of the discharged charge."""
    ilk_darbe = min((r["t_bas"] for r in kos if r["darbe"]), default=np.inf)
    for r in kos:
        if r["I_med"] > 0 and not r["darbe"] and not r["buyuk"] and r["t_son"] < ilk_darbe:
            return r["e"]
    return 0


def akim_korunmus(t, I, r):
    """True if the current is held constant over the whole pulse."""
    a, e = r["a"], r["e"]
    tp, ip = t[a:e + 1], I[a:e + 1]
    ref = r["t_on"] if r["i_on"] >= 0 else tp[0]
    im = abs(r["I_med"])
    sonra = (tp - ref) > 0.3
    k1 = np.all(np.abs(ip[sonra]) >= 0.95 * im) if np.any(sonra) else True
    ilk1 = ip[(tp - ref) <= 1.0 + ZAMAN_TOL]
    m1 = abs(np.median(ilk1)) if len(ilk1) else abs(ip[0])
    return bool(k1 and abs(abs(ip[-1]) - m1) <= 0.02 * m1)
