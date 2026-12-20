"""Kvasir v2 görüntülerini split_manifest.csv'ye göre train/val/test klasörlerine kopyalar.

Deneylerde kullanılan bölmeyi, resmi Kvasir v2 indirmesinden birebir yeniden kurar.
Kaynak klasöre hiçbir şey yazılmaz; yalnızca okunur.

Kullanım:
    python data/bolmeyi_uygula.py --kaynak data/kvasir-dataset-v2 --hedef data/kvasir_split

--kaynak : sınıf klasörlerini doğrudan içeren klasör (<kaynak>/<sınıf>/<dosya>.jpg)
--hedef  : oluşturulacak bölme kökü (<hedef>/<train|val|test>/<sınıf>/<dosya>.jpg)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

BURASI = Path(__file__).resolve().parent
MANIFEST = BURASI / "split_manifest.csv"
BILGI = BURASI / "split_info.json"


def sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", required=True, type=Path, help="Kvasir v2 kökü (sınıf klasörlerini içeren)")
    ap.add_argument("--hedef", required=True, type=Path, help="oluşturulacak bölme kökü")
    ap.add_argument("--kuru", action="store_true", help="yalnızca denetle, kopyalama")
    a = ap.parse_args()

    bilgi = json.loads(BILGI.read_text(encoding="utf-8"))
    ozet = sha256(MANIFEST)
    if ozet != bilgi["manifest_sha256"]:
        print(f"HATA: split_manifest.csv özeti split_info.json ile uyuşmuyor ({ozet})")
        return 1

    with open(MANIFEST, encoding="utf-8-sig", newline="") as f:
        satirlar = list(csv.DictReader(f))

    eksik = [s["rel_path"] for s in satirlar if not (a.kaynak / s["rel_path"]).is_file()]
    if eksik:
        print(f"HATA: kaynakta {len(eksik)} dosya yok (ilk 5): {eksik[:5]}")
        print("--kaynak olarak sınıf klasörlerini doğrudan içeren klasörü verin.")
        return 1

    sayim = Counter((s["split"], s["class"]) for s in satirlar)
    for bolum, siniflar in bilgi["bolum_sinif_sayilari"].items():
        for sinif, n in siniflar.items():
            if sayim[(bolum, sinif)] != n:
                print(f"HATA: {bolum}/{sinif} manifestte {sayim[(bolum, sinif)]}, split_info.json'da {n}")
                return 1

    if a.kuru:
        print(f"TAMAM (kuru): {len(satirlar)} dosyanın hepsi kaynakta mevcut, sayılar split_info.json ile aynı.")
        return 0

    kopyalanan = atlanan = 0
    for s in satirlar:
        kaynak = a.kaynak / s["rel_path"]
        hedef = a.hedef / s["split"] / s["rel_path"]
        if hedef.is_file() and hedef.stat().st_size == kaynak.stat().st_size:
            atlanan += 1
            continue
        hedef.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kaynak, hedef)
        kopyalanan += 1

    shutil.copy2(BILGI, a.hedef / BILGI.name)
    shutil.copy2(MANIFEST, a.hedef / MANIFEST.name)

    for bolum, siniflar in bilgi["bolum_sinif_sayilari"].items():
        for sinif, n in siniflar.items():
            m = sum(1 for _ in (a.hedef / bolum / sinif).glob("*.jpg"))
            if m != n:
                print(f"HATA: {bolum}/{sinif} hedefte {m} görüntü, beklenen {n}")
                return 1
    print(f"TAMAM: {kopyalanan} kopyalandı, {atlanan} zaten vardı -> {a.hedef}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
