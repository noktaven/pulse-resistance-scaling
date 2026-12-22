"""A123 set: pulse table from the raw HPPC check-ups.

Usage: python extract_a123.py <folder with the files written by download.py> <output.csv>
The capacity at each check-up is taken from 1-Data_Summary.tab in the same folder.
"""
import os
import re
import io
import sys
import csv
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import extract_common as O


ANMA_AH = 2.5
ISTEK_ADIM = {2: -2.5, 6: 2.5, 12: -12.5, 16: 5.0, 22: -25.0, 26: 10.0, 32: -37.5, 36: 20.0}


def nominal(yon, med_abs, max_abs):
    if yon == "bosalma":
        ad, x = np.array([2.5, 12.5, 25.0, 37.5]), med_abs
    else:
        ad, x = np.array([2.5, 5.0, 10.0, 20.0]), max_abs
    k = ad[np.argmin(np.abs(ad - x))]
    return float(k) if abs(x - k) <= 0.25 * k else round(x, 2)


def istek(r):
    """Programmed current: from the programme step, otherwise the nominal value."""
    adim = int(r["anahtar"]) % 1000
    if r["darbe"] and adim in ISTEK_ADIM:
        return ISTEK_ADIM[adim]
    if np.isfinite(r["I_nom"]):
        return (-1.0 if r["yon"] == "bosalma" else 1.0) * r["I_nom"]
    return np.nan


AYAR = O.Ayar("a123", esik_buyuk=4.0, anma_Ah=ANMA_AH, nominal=nominal, soc_adim_min_ah=0.03,
              soc_adim_min_dinl=100.0,
              istek=istek)


def ozet_kapasite(yol):
    """1C capacity per cell and check-up from the summary table of the dataset."""
    kap = {"95k": {}, "206k": {}, "300k": {}}
    with open(yol, encoding="utf-8") as f:
        r = list(csv.reader(f, delimiter="\t"))
    bas = next(i for i, s in enumerate(r) if len(s) > 2 and s[0] == "Months" and s[2] == "Cycles")
    for s in r[bas + 1:]:
        try:
            c = int(float(s[2]))
        except (ValueError, IndexError):
            continue
        for i, k in zip((4, 5, 6), ("95k", "206k", "300k")):
            try:
                v = float(s[i])
            except (ValueError, IndexError):
                continue
            if v > 0:
                kap[k].setdefault(c, v)
    return kap


def kapasite_bul(kap_tab, hucre, cevrim):
    """Capacity at a check-up; interpolated between the neighbours if missing."""
    d = kap_tab.get(hucre, {})
    if cevrim in d:
        return d[cevrim], "ozet_tablo_1C"
    alt = [c for c in d if c < cevrim]
    ust = [c for c in d if c > cevrim]
    if alt and ust:
        a, b = max(alt), min(ust)
        return d[a] + (d[b] - d[a]) * (cevrim - a) / (b - a), "ara_deger"
    return np.nan, "yok"


def meta_cozumle(uye, yol):
    kaynak = uye or os.path.basename(yol)
    h = re.search(r"(\d+k) km case/Cycle (\d+)/", kaynak)
    if not h:
        raise ValueError(f"ad cozulemedi: {kaynak}")
    return dict(parca="a123", hucre=h.group(1), birim=h.group(1), kontrol=int(h.group(2)), dosya=kaynak)


def dosya_isle(yol, kap_tab):
    metin, uye = O.metin_oku(yol, "utf-8")
    meta = meta_cozumle(uye, yol)
    bas_satirlar = metin[:8000].splitlines()
    hb = next(i for i, x in enumerate(bas_satirlar) if x.startswith("Time Stamp"))
    seri = next((re.search(r"(SN\d+)", x).group(1) for x in bas_satirlar[:hb]
                 if x.startswith("Battery Name") and re.search(r"SN\d+", x)), "?")
    i = metin.find("Time Stamp")
    j1 = metin.find("\n", i)
    j2 = metin.find("\n", j1 + 1)
    istenen = {"Step", "Prog Time", "Procedure", "Voltage", "Current", "Temperature", "Capacity"}
    d = pd.read_csv(io.StringIO(metin[i:j1] + "\n" + metin[j2 + 1:]), usecols=lambda c: c.strip() in istenen,
                    low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    p = d["Prog Time"].astype(str).str.strip().str.split(":", expand=True)
    t = (p[0].astype(float) * 3600 + p[1].astype(float) * 60 + p[2].astype(float)).to_numpy(float)
    I = pd.to_numeric(d["Current"], errors="coerce").to_numpy(float)
    kod, _ = pd.factorize(d["Procedure"].astype(str))
    anahtar = kod.astype(np.int64) * 1000 + pd.to_numeric(d["Step"], errors="coerce").fillna(-1).to_numpy(np.int64)
    Ah = pd.to_numeric(d["Capacity"], errors="coerce").to_numpy(float) if "Capacity" in d else None
    T = pd.to_numeric(d["Temperature"], errors="coerce").to_numpy(float) if "Temperature" in d else None
    V = pd.to_numeric(d["Voltage"], errors="coerce").to_numpy(float)
    kos, q = O.yapi_cikar(t, I, anahtar, AYAR)
    if Ah is None:
        Ah = q
    kap, meta["kap_kaynak"] = kapasite_bul(kap_tab, meta["hucre"], meta["kontrol"])
    satir = O.satirlar(t, V, I, T, Ah, kos, AYAR, O.tam_dolu_ornegi(kos), kap, meta)
    return satir, meta, seri


def main():
    klasor, cikti = sys.argv[1:3]
    kap_tab = ozet_kapasite(os.path.join(klasor, "1-Data_Summary.tab"))
    adaylar, seriler = {}, {}
    for y in O.girdi_dosyalari(klasor, lambda u: u.endswith("HPPC.csv")):
        satir, meta, seri = dosya_isle(y, kap_tab)
        adaylar.setdefault((meta["hucre"], meta["kontrol"]), []).append((satir, meta, seri))
        seriler.setdefault(meta["hucre"], Counter())[seri] += 1
    hucre_seri = {h: c.most_common(1)[0][0] for h, c in seriler.items()}
    tum = []
    for (h, _), L in sorted(adaylar.items()):
        # files with another serial number are dropped; of several files of one check-up the most complete is used
        uygun = [x for x in L if x[2] == hucre_seri[h]]
        if uygun:
            tum += min(uygun, key=lambda x: (-max((s["sira_soc"] for s in x[0]), default=0), -len(x[0]),
                                             len(os.path.basename(x[1]["dosya"])), x[1]["dosya"]))[0]
    df = pd.DataFrame(tum)
    df["kontrol_sira"] = df.groupby("hucre")["kontrol"].rank(method="dense").astype(int) - 1
    df = df[O.SUTUNLAR].sort_values(["hucre", "kontrol"], kind="stable")
    df.to_csv(cikti, index=False, float_format="%.10g")
    print(len(df), "rows")


if __name__ == "__main__":
    main()
