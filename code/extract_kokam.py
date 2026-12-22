"""Kokam set: pulse table from the raw HPPC check-ups.

Usage: python extract_kokam.py <folder with the files written by download.py> <output.csv>
"""
import os
import re
import io
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import extract_common as O


ANMA_AH = 5.0
ISTEK_LINE = {11: -1.0, 14: 1.0, 18: -5.0, 21: 5.0, 25: -15.0, 28: 15.0}


def nominal(yon, med_abs, max_abs):
    adaylar = np.array([1.0, 5.0, 15.0])
    k = adaylar[np.argmin(np.abs(adaylar - med_abs))]
    return float(k) if abs(med_abs - k) <= 0.2 * k else round(med_abs, 2)


def istek(r):
    """Programmed current: from the programme line, otherwise the nominal value."""
    k = int(r["anahtar"])
    if k in ISTEK_LINE:
        return ISTEK_LINE[k]
    if np.isfinite(r["I_nom"]):
        return (-1.0 if r["yon"] == "bosalma" else 1.0) * r["I_nom"]
    return np.nan


AYAR = O.Ayar("kokam", esik_buyuk=10.0, anma_Ah=ANMA_AH,
              nominal=nominal, soc_adim_min_ah=0.2, istek=istek)


def meta_cozumle(uye, yol):
    kaynak = uye or os.path.basename(yol)
    m = re.search(r"(Pack_\d+_\d+_\d+)", kaynak)
    h = re.search(r"Deg_(\d+)_HPPC_(\d+)_Cyc", kaynak)
    if not h:
        raise ValueError(f"ad cozulemedi: {kaynak}")
    return dict(parca="kokam", hucre=h.group(1), birim=m.group(1) if m else "?", kontrol=int(h.group(2)),
                dosya=kaynak, kap_kaynak="hppc_net_ah")


def dosya_isle(yol):
    metin, uye = O.metin_oku(yol, "latin-1")
    meta = meta_cozumle(uye, yol)
    i = metin.find("~Time[s]")
    bas = metin[i + 1: metin.find("\n", i)].strip().split(",")
    istenen = ["Time[s]", "Line", "U[V]", "I[A]", "Ah[Ah]", "T1[°C]"]
    use = [c for c in istenen if c in bas]
    d = pd.read_csv(io.StringIO(metin[i + 1:]), usecols=use, low_memory=False)
    t = pd.to_numeric(d["Time[s]"], errors="coerce").to_numpy(float)
    I = pd.to_numeric(d["I[A]"], errors="coerce").to_numpy(float)
    anahtar = pd.to_numeric(d["Line"], errors="coerce").fillna(-1).to_numpy(np.int64)
    Ah = pd.to_numeric(d["Ah[Ah]"], errors="coerce").to_numpy(float) if "Ah[Ah]" in d else None
    T = pd.to_numeric(d["T1[°C]"], errors="coerce").to_numpy(float) if "T1[°C]" in d else None
    V = pd.to_numeric(d["U[V]"], errors="coerce").to_numpy(float)
    kos, q = O.yapi_cikar(t, I, anahtar, AYAR)
    if Ah is None:
        Ah = q
    ref_i = O.tam_dolu_ornegi(kos)
    kap = float(Ah[ref_i] - np.nanmin(Ah[ref_i:]))
    return O.satirlar(t, V, I, T, Ah, kos, AYAR, ref_i, kap, meta)


def main():
    klasor, cikti = sys.argv[1:3]
    tum = []
    for y in O.girdi_dosyalari(klasor, lambda u: "/HPPC/" in u):
        tum += dosya_isle(y)
    df = pd.DataFrame(tum)
    df["kontrol_sira"] = df.groupby("hucre")["kontrol"].rank(method="dense").astype(int) - 1
    df = df[O.SUTUNLAR].sort_values(["birim", "hucre", "kontrol"], kind="stable")
    df.to_csv(cikti, index=False, float_format="%.10g")
    print(len(df), "rows")


if __name__ == "__main__":
    main()
