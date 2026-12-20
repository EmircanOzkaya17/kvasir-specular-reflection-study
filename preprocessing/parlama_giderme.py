"""Endoskopi görüntülerinde parlama (specular reflection) giderme — deney için güvenli sürüm.

Temel algoritma codes/process.py'deki "Geliştirilmiş Yöntem" ile aynıdır
(HSV eşikleme + koyu hale yakalama + çok ölçekli normalize konvolüsyon + yumuşak geçiş).
Bu sürümde dört düzeltme var:

  1. Türkçe karakterli yollar: cv2.imread/imwrite yerine np.fromfile + imdecode/imencode.
     Okunamayan/yazılamayan her dosya raporlanır; sessizce atlanmaz.
  2. Çözünürlükten bağımsızlık: tüm piksel cinsinden parametreler (alan eşikleri,
     çekirdekler, bulanıklık sigmaları) 720x576 referansına göre ölçeklenir.
  3. Ekran yazısı koruması: Kvasir v2'deki 3 ekran düzeni için ayrı, dar koruma
     dikdörtgenleri + görüntü başına yeşil konum kutusu tespiti.
  4. Çıktı varsayılan olarak PNG (kayıpsız): işlenmiş kol ikinci kez JPEG'e sıkıştırılmaz.

Kullanım için README.md dosyasına bakın.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

GECERLI_UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT_ADLARI = ("train", "val", "test")

# Parametrelerin ayarlandığı referans çözünürlük (veri setinin %64'ü bu boyutta).
REF_W, REF_H = 720, 576

# ---------------------------------------------------------------------------
# Ekran yazısı koruma bölgeleri (piksel; x0, y0, x1, y1).
# Her düzen için train bölümündeki 400 görüntünün "keskin kenar sıklığı"
# haritasından okunmuştur: sabit yerdeki yazılar yüksek sıklık verir.
# ---------------------------------------------------------------------------
DUZEN_YAZI_BOLGELERI: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {
    # (genişlik, yükseklik)
    (720, 576): [
        (20, 0, 215, 85),     # sol üst: alternatif düzenin video/ölçek satırları
        (40, 78, 105, 122),   # ID / Name
        (40, 140, 205, 285),  # Sex/Age, D.O.B., tarih, saat, lm:A5, G:N
        (40, 335, 165, 402),  # □□□/□□□, 0/1, Fh:A1 Cm:1
        (40, 465, 155, 545),  # Comment: + küçük ikon
        (340, 468, 365, 495), # alt ortadaki küçük kare
        (625, 432, 668, 478), # sağ alt ikon
    ],
    (1280, 1024): [
        (25, 15, 110, 120),     # NAME / ID / yaş
        (745, 15, 960, 50),     # AGE / SEX
        (1110, 15, 1265, 85),   # tarih / saat (sağ üst)
        (25, 905, 205, 1015),   # COMMENT / Dr / Facility
        (960, 940, 1265, 1015), # sağ alt durum yazıları
    ],
    (1920, 1072): [
        (95, 10, 335, 475),     # sol sütundaki tüm yazılar (doku dışında)
    ],
}
YAZI_PAYI = 4  # dikdörtgenlere her yönden eklenen güvenlik payı (px)


def olcek(h: int, w: int) -> float:
    """Görüntünün 720x576 referansına göre doğrusal ölçeği."""
    return math.sqrt((h * w) / (REF_W * REF_H))


def tek(n: float) -> int:
    """En yakın tek tamsayı (çekirdek boyutları için), en az 1."""
    n = max(1, int(round(n)))
    return n if n % 2 == 1 else n + 1


# ---------------------------------------------------------------------------
# 1) Türkçe karakter güvenli okuma / yazma
# ---------------------------------------------------------------------------
def goruntu_oku(yol: Path | str) -> np.ndarray:
    veri = np.fromfile(str(yol), dtype=np.uint8)
    img = cv2.imdecode(veri, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Görüntü okunamadı: {yol}")
    return img


def goruntu_yaz(yol: Path | str, img: np.ndarray, jpg_kalite: int = 95) -> None:
    yol = Path(yol)
    uzanti = yol.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, jpg_kalite] if uzanti in (".jpg", ".jpeg") else \
             [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(uzanti, img, params)
    if not ok:
        raise IOError(f"Görüntü kodlanamadı: {yol}")
    yol.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(yol))


# ---------------------------------------------------------------------------
# 3) Ekran yazısı koruma maskesi
# ---------------------------------------------------------------------------
def _yesil_kutu_maskesi(img: np.ndarray) -> np.ndarray:
    """Sol alttaki yeşil endoskop konum kutusunu (varsa) görüntü başına bulur."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yesil = cv2.inRange(hsv, (70, 120, 80), (95, 255, 255))
    maske = np.zeros((h, w), np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(yesil)
    for i in range(1, n):
        x, y, bw, bh, alan = st[i]
        dolu = alan / float(bw * bh)
        if (alan > 0.01 * h * w and dolu > 0.6
                and x < 0.5 * w and y + bh > 0.5 * h):
            p = max(3, int(0.006 * w))
            maske[max(0, y - p):min(h, y + bh + p), max(0, x - p):min(w, x + bw + p)] = 255
    return maske


def _yedek_koruma(h: int, w: int) -> np.ndarray:
    """Bilinmeyen düzenler için orijinal koddaki (geniş) oransal bölgeler."""
    m = np.zeros((h, w), np.uint8)
    m[0:int(h * 0.62), 0:int(w * 0.23)] = 255
    m[int(h * 0.54):h, 0:int(w * 0.36)] = 255
    m[int(h * 0.72):h, int(w * 0.84):w] = 255
    return m


def yazi_koruma_maskesi(img: np.ndarray) -> tuple[np.ndarray, str]:
    """Döner: (maske, düzen_adı). Maske 255 = dokunma."""
    h, w = img.shape[:2]
    bolgeler = DUZEN_YAZI_BOLGELERI.get((w, h))
    if bolgeler is None:
        return _yedek_koruma(h, w), f"bilinmeyen_{w}x{h}"
    m = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in bolgeler:
        m[max(0, y0 - YAZI_PAYI):min(h, y1 + YAZI_PAYI),
          max(0, x0 - YAZI_PAYI):min(w, x1 + YAZI_PAYI)] = 255
    m |= _yesil_kutu_maskesi(img)
    return m, f"{w}x{h}"


def cerceve_maskesi(v: np.ndarray) -> np.ndarray:
    """Endoskop görüntüsünü çevreleyen siyah çerçeve (V < 25)."""
    return ((v < 25).astype(np.uint8) * 255)


# ---------------------------------------------------------------------------
# 2) Ölçekli parlama + hale tespiti
# ---------------------------------------------------------------------------
def parlama_tespit(img: np.ndarray, koruma: np.ndarray):
    h, w = img.shape[:2]
    s = olcek(h, w)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, sat, v = cv2.split(hsv)
    min_rgb = np.min(img, axis=2)

    k_yerel = tek(35 * s)
    local_v = cv2.GaussianBlur(v, (k_yerel, k_yerel), 0)
    v_diff = v.astype(np.int16) - local_v.astype(np.int16)

    ham = (((v > 220) & (sat < 65))
           | ((v > 180) & (min_rgb > 145) & (v_diff > 25))
           | ((v > 238) & (min_rgb > 190))).astype(np.uint8) * 255
    ham[koruma > 0] = 0
    ham[v < 30] = 0

    # Alan filtresi: referansta 1–2500 px, alanla (s^2) ölçeklenir.
    alan_min, alan_max = 1.0 * s * s, 2500.0 * s * s
    kontur, _ = cv2.findContours(ham, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cekirdek = np.zeros_like(ham)
    for c in kontur:
        if alan_min <= cv2.contourArea(c) < alan_max:
            cv2.drawContours(cekirdek, [c], -1, 255, -1)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tek(3 * s),) * 2)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tek(7 * s),) * 2)
    genis = cv2.dilate(cekirdek, k3)
    hale_halka = cv2.dilate(cekirdek, k7) - cekirdek
    koyu_hale = (hale_halka > 0) & ((v < local_v - 8) | ((sat < 80) & (v < local_v)))

    onarim = genis.copy()
    onarim[koyu_hale] = 255
    onarim = cv2.dilate(onarim, k3)
    onarim[koruma > 0] = 0
    # Siyah görüntü çerçevesi "koyu hale" koşulunu sağlar; onarılırsa doku rengi
    # çerçeveye taşar. Çerçeve pikselleri onarımdan çıkarılır.
    onarim[cerceve_maskesi(v) > 0] = 0
    return cekirdek, onarim, local_v


def onar(img, cekirdek, onarim, local_v):
    """Çok ölçekli normalize konvolüsyon + yumuşak geçiş (sigmalar ölçekli)."""
    if not np.any(onarim):
        return img.copy()
    h, w = img.shape[:2]
    s = olcek(h, w)
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]

    gecerli = (onarim == 0) & (v > 35) & (v >= (local_v.astype(np.int16) - 5))
    w_f = gecerli.astype(np.float32)
    img_f = img.astype(np.float32)
    agirlikli = img_f * w_f[..., None]

    def bulanik(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigmaX=sigma * s)

    renk = {}
    yogun = {}
    for ad, sig in (("ince", 3.0), ("orta", 9.0), ("kaba", 20.0)):
        pay = bulanik(agirlikli, sig)
        payda = bulanik(w_f, sig)[..., None]
        renk[ad] = pay / (payda + 1e-5)
        yogun[ad] = payda

    a_orta = np.clip(yogun["orta"] / 0.10, 0.0, 1.0)
    taban = a_orta * renk["orta"] + (1.0 - a_orta) * renk["kaba"]
    a_ince = np.clip(yogun["ince"] / 0.15, 0.0, 1.0)
    dolgu = a_ince * renk["ince"] + (1.0 - a_ince) * taban

    yuksek_frek = img_f - bulanik(img_f, 1.5)
    dolgu = np.clip(dolgu + yuksek_frek * 0.12, 0, 255)

    k_tuy = tek(5 * s)
    alfa = cv2.GaussianBlur(onarim.astype(np.float32) / 255.0, (k_tuy, k_tuy), sigmaX=1.2 * s)
    alfa = np.clip(np.maximum(alfa, cekirdek.astype(np.float32) / 255.0) * 1.15, 0.0, 1.0)
    alfa[cerceve_maskesi(v) > 0] = 0.0  # yumuşak geçiş de çerçeveye taşmasın
    alfa = alfa[..., None]

    sonuc = alfa * dolgu + (1.0 - alfa) * img_f
    return np.clip(np.rint(sonuc), 0, 255).astype(np.uint8)


def parlama_gider(img: np.ndarray):
    """Tek görüntü için uçtan uca işlem. Döner: (çıktı, bilgi sözlüğü, maskeler)."""
    koruma, duzen = yazi_koruma_maskesi(img)
    cekirdek, onarim, local_v = parlama_tespit(img, koruma)
    cikti = onar(img, cekirdek, onarim, local_v)
    n = cekirdek.size
    bilgi = {
        "duzen": duzen,
        "parlama_cekirdek_%": round(100 * np.count_nonzero(cekirdek) / n, 4),
        "onarim_maskesi_%": round(100 * np.count_nonzero(onarim) / n, 4),
    }
    return cikti, bilgi, (cekirdek, onarim, koruma)


# ---------------------------------------------------------------------------
# Toplu işlem
# ---------------------------------------------------------------------------
def _girdileri_bul(girdi: Path) -> list[Path]:
    """train/val/test varsa yalnızca onları tarar (iç içe kopya klasörleri alınmaz)."""
    splitler = [girdi / s for s in SPLIT_ADLARI if (girdi / s).is_dir()]
    kokler = splitler if splitler else [girdi]
    dosyalar = []
    for k in kokler:
        dosyalar += [f for f in k.rglob("*")
                     if f.is_file() and f.suffix.lower() in GECERLI_UZANTILAR
                     and not f.name.startswith(".")]
    return sorted(dosyalar)


def _isci_baslat():
    cv2.setNumThreads(1)  # süreç başına tek iş parçacığı; paralellik süreçlerden gelir


def _tek_is(args):
    kaynak, hedef, jpg_kalite = args
    try:
        img = goruntu_oku(kaynak)
        cikti, bilgi, _ = parlama_gider(img)
        goruntu_yaz(hedef, cikti, jpg_kalite)
        if not Path(hedef).exists():
            raise IOError("yazma sonrası dosya bulunamadı")
        return str(kaynak), str(hedef), bilgi, None
    except Exception as e:  # her hata kaydedilir, iş durmaz
        return str(kaynak), str(hedef), None, f"{type(e).__name__}: {e}"


def tum_veri(girdi: Path, cikti: Path, bicim: str, isci: int, uzerine_yaz: bool, jpg_kalite: int):
    dosyalar = _girdileri_bul(girdi)
    if not dosyalar:
        sys.exit(f"HATA: '{girdi}' altında görüntü bulunamadı.")
    isler, atlanan = [], 0
    for f in dosyalar:
        hedef = (cikti / f.relative_to(girdi)).with_suffix("." + bicim)
        if hedef.exists() and not uzerine_yaz:
            atlanan += 1
            continue
        isler.append((f, hedef, jpg_kalite))

    print(f"Girdi: {len(dosyalar)} görüntü | işlenecek: {len(isler)} | zaten var (atlandı): {atlanan}")
    print(f"Çıktı biçimi: {bicim.upper()} | işçi sayısı: {isci}")
    cikti.mkdir(parents=True, exist_ok=True)

    hatalar, satirlar = [], []
    t0 = time.time()
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x  # noqa: E731

    with ProcessPoolExecutor(max_workers=isci, initializer=_isci_baslat) as ex:
        for kaynak, hedef, bilgi, hata in tqdm(ex.map(_tek_is, isler, chunksize=8),
                                               total=len(isler), desc="Parlama gideriliyor"):
            if hata:
                hatalar.append((kaynak, hata))
            else:
                satirlar.append({"kaynak": os.path.relpath(kaynak, girdi),
                                 "cikti": os.path.relpath(hedef, cikti), **bilgi})

    if satirlar:
        log = cikti / "islem_kaydi.csv"
        yeni = not log.exists() or uzerine_yaz
        with open(log, "w" if yeni else "a", newline="", encoding="utf-8-sig") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(satirlar[0].keys()))
            if yeni:
                wr.writeheader()
            wr.writerows(satirlar)

    # Son doğrulama: her girdinin bir çıktısı olmalı.
    eksik = [f for f in dosyalar
             if not (cikti / f.relative_to(girdi)).with_suffix("." + bicim).exists()]
    sure = time.time() - t0
    print(f"\nSüre: {sure/60:.1f} dk | başarılı: {len(satirlar)} | hata: {len(hatalar)} | eksik çıktı: {len(eksik)}")
    hata_dosyasi = cikti / "hatalar.txt"
    if hata_dosyasi.exists() and not hatalar:
        hata_dosyasi.unlink()  # önceki çalıştırmadan kalan eski hata listesi
    if hatalar:
        with open(hata_dosyasi, "w", encoding="utf-8") as fh:
            for k, h in hatalar:
                fh.write(f"{k}\t{h}\n")
        print(f"Hatalar '{cikti / 'hatalar.txt'}' dosyasına yazıldı.")
    if eksik or hatalar:
        sys.exit("HATA: Tüm görüntüler işlenemedi. Deneyden önce yukarıdaki sorunu giderin.")
    print("TAMAM: Girdideki her görüntünün işlenmiş karşılığı mevcut.")


def ornek(girdi: Path, cikti: Path, adet: int, tohum: int, split: str):
    """Sınıf başına N örnek KOPYALAR; before / after / maske / yan yana görsel üretir."""
    import random
    import shutil
    random.seed(tohum)
    kok = girdi / split if (girdi / split).is_dir() else girdi
    siniflar = sorted(d for d in kok.iterdir() if d.is_dir())
    if not siniflar:
        sys.exit(f"HATA: '{kok}' altında sınıf klasörü yok.")
    satirlar = []
    for sd in siniflar:
        dosyalar = sorted(f for f in sd.iterdir() if f.suffix.lower() in GECERLI_UZANTILAR)
        for i, f in enumerate(random.sample(dosyalar, min(adet, len(dosyalar))), 1):
            ad = f"{i:02d}_{f.stem[:8]}"
            hedef = cikti / sd.name
            once = hedef / "1_before" / f"{ad}{f.suffix.lower()}"
            once.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, once)  # KOPYA: kaynak yerinde kalır
            img = goruntu_oku(once)
            t = time.perf_counter()
            sonra, bilgi, (cekirdek, onarim, koruma) = parlama_gider(img)
            ms = (time.perf_counter() - t) * 1000
            goruntu_yaz(hedef / "2_after" / f"{ad}.png", sonra)
            ov = img.copy()
            ov[onarim > 0] = (0, 0, 255)
            kn, _ = cv2.findContours(koruma, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, kn, -1, (0, 255, 255), max(2, img.shape[1] // 400))
            goruntu_yaz(hedef / "3_maske" / f"{ad}.png", ov)
            goruntu_yaz(hedef / "4_yan_yana" / f"{ad}.jpg", np.hstack([img, sonra]), 92)
            satirlar.append({"sinif": sd.name, "dosya": f.name, **bilgi, "sure_ms": round(ms, 1)})
            print(f"{sd.name:24s} {ad}  {bilgi['duzen']:10s} parlama %{bilgi['parlama_cekirdek_%']:.2f}  {ms:.0f} ms")
    with open(cikti / "ozet.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(satirlar[0].keys()))
        wr.writeheader()
        wr.writerows(satirlar)
    print(f"\nÖrnekler '{cikti}' altına yazıldı.")


def main():
    p = argparse.ArgumentParser(description="Endoskopi parlama giderme (güvenli sürüm)")
    alt = p.add_subparsers(dest="komut", required=True)

    a = alt.add_parser("tum-veri", help="Tüm veri setini işler, klasör yapısını korur")
    a.add_argument("--girdi", required=True, type=Path,
                   help="train/val/test klasörlerini içeren kök (örn. ...\\kvasir_split\\kvasir_split)")
    a.add_argument("--cikti", required=True, type=Path)
    a.add_argument("--bicim", choices=["png", "jpg"], default="png",
                   help="png = kayıpsız (önerilen). jpg seçilirse işlenmemiş kolu da aynı kaliteyle yeniden kaydedin.")
    a.add_argument("--jpg-kalite", type=int, default=95)
    a.add_argument("--isci", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a.add_argument("--uzerine-yaz", action="store_true", help="Var olan çıktıları yeniden üret")

    b = alt.add_parser("ornek", help="Sınıf başına N örnek kopyalayıp before/after üretir")
    b.add_argument("--girdi", required=True, type=Path)
    b.add_argument("--cikti", required=True, type=Path)
    b.add_argument("--adet", type=int, default=5)
    b.add_argument("--tohum", type=int, default=0)
    b.add_argument("--split", default="train")

    arg = p.parse_args()
    if arg.komut == "tum-veri":
        tum_veri(arg.girdi, arg.cikti, arg.bicim, arg.isci, arg.uzerine_yaz, arg.jpg_kalite)
    else:
        ornek(arg.girdi, arg.cikti, arg.adet, arg.tohum, arg.split)


if __name__ == "__main__":
    main()
