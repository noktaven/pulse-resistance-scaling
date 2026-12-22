"""Downloads the HPPC files of the Kokam and A123 sets from the public records, member by member (HTTP range requests).

Usage: python download.py kokam <folder>    or    python download.py a123 <folder>
Members are stored compressed (.uye) and listed in manifest.csv; the extraction scripts read them directly.
"""
import sys, os, struct, zlib, time, csv, re, urllib.request, urllib.error

sys.stdout.reconfigure(encoding="utf-8")
UA = "generic-research-client/0.1"
BEKLE = 0.4

KAYNAK = {
    "kokam": [("Raw_Data.zip", "https://zenodo.org/api/records/10207731/files/Raw_Data.zip/content",
               re.compile(r"^Raw_Data/Data/Cell/Pack_[^/]+/\d+_Cyc/HPPC/[^/]+\.txt$"))],
    "a123": [("2-95k km case.zip", "https://borealisdata.ca/api/access/datafile/652693",
              re.compile(r"(?i)hppc\.csv$")),
             ("3-206k km case.zip", "https://borealisdata.ca/api/access/datafile/652694",
              re.compile(r"(?i)hppc\.csv$")),
             ("4-300k km case.zip", "https://borealisdata.ca/api/access/datafile/652727",
              re.compile(r"(?i)hppc\.csv$"))],
}
KUCUK = {"a123": [("0-Readme.txt", "https://borealisdata.ca/api/access/datafile/652728"),
                  ("1-Data_Summary.tab", "https://borealisdata.ca/api/access/datafile/652729")],
         "kokam": [("README.txt", "https://zenodo.org/api/records/10207731/files/README.txt/content")]}


def istek(url, bas=None, son=None):
    h = {"User-Agent": UA}
    if bas is not None:
        h["Range"] = f"bytes={bas}-{son}"
    for deneme in range(4):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=180)
            return r
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print("HTTP 429 received, stopping", flush=True)
                sys.exit(2)
            if e.code in (500, 502, 503, 504) and deneme < 3:
                time.sleep(10 * (deneme + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if deneme < 3:
                time.sleep(10 * (deneme + 1))
                continue
            raise


def oku_hepsi(r):
    parca = []
    while True:
        b = r.read(1 << 20)
        if not b:
            break
        parca.append(b)
    return b"".join(parca)


def cozumle(url):
    r = istek(url, 0, 0)
    cr = r.headers.get("Content-Range")
    r.read()
    if not cr:
        raise SystemExit("Range desteklenmiyor")
    return int(cr.split("/")[-1]), r.geturl()


def merkez(url):
    n, son_url = cozumle(url)
    kuyruk = min(n, 1 << 20)
    veri = oku_hepsi(istek(son_url, n - kuyruk, n - 1))
    i = veri.rfind(b"PK\x05\x06")
    _, _, _, _, toplam, cd_boy, cd_ofs, _ = struct.unpack("<IHHHHIIH", veri[i:i + 22])
    if cd_ofs == 0xFFFFFFFF or toplam == 0xFFFF or cd_boy == 0xFFFFFFFF:
        j = veri.rfind(b"PK\x06\x07")
        z64ofs = struct.unpack("<Q", veri[j + 8:j + 16])[0]
        z = oku_hepsi(istek(son_url, z64ofs, z64ofs + 55))
        toplam, cd_boy, cd_ofs = struct.unpack("<QQQ", z[32:56])
    cd = oku_hepsi(istek(son_url, cd_ofs, cd_ofs + cd_boy - 1))
    uyeler, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (yontem, _, _, crc, csize, usize, nlen, elen, clen, _, _, _, lofs) = struct.unpack(
            "<HHHIIIHHHHHII", cd[p + 10:p + 46])
        ad = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        ek = cd[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q + 4 <= len(ek):
            hid, hl = struct.unpack("<HH", ek[q:q + 4])
            if hid == 1:
                al, k = ek[q + 4:q + 4 + hl], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", al[k:k + 8])[0]; k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", al[k:k + 8])[0]; k += 8
                if lofs == 0xFFFFFFFF:
                    lofs = struct.unpack("<Q", al[k:k + 8])[0]; k += 8
            q += 4 + hl
        uyeler.append(dict(ad=ad, yontem=yontem, crc=crc, csize=csize, usize=usize, lofs=lofs))
        p += 46 + nlen + elen + clen
    return n, son_url, uyeler


def ac(ham, yontem):
    if yontem == 8:
        return zlib.decompress(ham, -15)
    if yontem == 9:
        import inflate64
        return inflate64.Inflater().inflate(ham)
    if yontem == 0:
        return ham
    raise ValueError(f"yontem {yontem}")


def guvenli_ad(zipad, ad):
    on = zipad.split(" ")[0].split("-")[-1] if zipad.endswith("case.zip") else ""
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", ad)
    return (on + "__" if on else "") + s


def main():
    kaynak, hedef = sys.argv[1], sys.argv[2]
    os.makedirs(hedef, exist_ok=True)
    man_yol = os.path.join(hedef, "manifest.csv")
    tamam = set()
    if os.path.exists(man_yol):
        with open(man_yol, encoding="utf-8") as f:
            for s in csv.DictReader(f):
                if s["durum"] == "tamam":
                    tamam.add((s["zip"], s["uye"]))
    yeni = not os.path.exists(man_yol)
    mf = open(man_yol, "a", newline="", encoding="utf-8")
    yaz = csv.writer(mf)
    if yeni:
        yaz.writerow(["zip", "uye", "yontem", "crc", "csize", "usize", "dosya", "durum"])
    for ad, url in KUCUK[kaynak]:
        yol = os.path.join(hedef, ad)
        if not os.path.exists(yol):
            open(yol, "wb").write(oku_hepsi(istek(url)))
            time.sleep(BEKLE)
    t0 = time.time()
    toplam_b = 0
    for zipad, url, desen in KAYNAK[kaynak]:
        n, son_url, uyeler = merkez(url)
        sec = [u for u in uyeler if desen.search(u["ad"])]
        print(f"{zipad}: {len(uyeler)} members, selected {len(sec)}, "
              f"sikistirilmis toplam {sum(u['csize'] for u in sec)/1e6:.1f} MB", flush=True)
        cozum_zaman = time.time()
        for i, u in enumerate(sec):
            if (zipad, u["ad"]) in tamam:
                continue
            if time.time() - cozum_zaman > 600:
                _, son_url = cozumle(url)
                cozum_zaman = time.time()
            dosya = guvenli_ad(zipad, u["ad"]) + ".uye"
            for deneme in range(3):
                try:
                    bas = oku_hepsi(istek(son_url, u["lofs"], u["lofs"] + 29))
                    assert bas[:4] == b"PK\x03\x04", "yerel baslik yok"
                    nlen, elen = struct.unpack("<HH", bas[26:30])
                    v0 = u["lofs"] + 30 + nlen + elen
                    ham = oku_hepsi(istek(son_url, v0, v0 + u["csize"] - 1))
                    assert len(ham) == u["csize"], "eksik bayt"
                    acik = ac(ham, u["yontem"])
                    assert len(acik) == u["usize"], "acik boyut tutmuyor"
                    assert (zlib.crc32(acik) & 0xFFFFFFFF) == u["crc"], "CRC tutmuyor"
                    del acik
                    open(os.path.join(hedef, dosya), "wb").write(ham)
                    durum = "tamam"
                    break
                except urllib.error.HTTPError as e:
                    durum = f"http{e.code}"
                    _, son_url = cozumle(url)
                    cozum_zaman = time.time()
                    time.sleep(5)
                except AssertionError as e:
                    durum = "hata:" + str(e)
                    time.sleep(5)
            yaz.writerow([zipad, u["ad"], u["yontem"], u["crc"], u["csize"], u["usize"], dosya, durum])
            mf.flush()
            toplam_b += u["csize"]
            if i % 10 == 0:
                print(f"  {i+1}/{len(sec)} {durum} {toplam_b/1e6:.0f} MB {time.time()-t0:.0f} s", flush=True)
            time.sleep(BEKLE)
    mf.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
