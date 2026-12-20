"""Ekran yazısı koruma bölgelerinin nasıl belirlendiğini yeniden üretir (isteğe bağlı).

Her çözünürlük (= ekran düzeni) için train bölümünden en çok 400 görüntü alınır ve
her pikselde "keskin kenar" görülme sıklığı hesaplanır. Ekran yazıları her görüntüde
aynı yerde olduğu için parlak görünür; parlama ve doku rastgele dağıldığı için sönük kalır.
parlama_giderme.py içindeki DUZEN_YAZI_BOLGELERI dikdörtgenleri bu haritalardan okunmuştur.
Çıktı görselinde kırmızı çerçeveler kullanılan koruma bölgeleridir.

Kullanım:
  python yazi_bolgesi_haritasi.py --train "...\\kvasir_split\\kvasir_split\\train" --cikti belgeler
"""
import argparse
import collections
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from parlama_giderme import DUZEN_YAZI_BOLGELERI, YAZI_PAYI, goruntu_oku, goruntu_yaz


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--cikti", default=Path("belgeler"), type=Path)
    p.add_argument("--adet", type=int, default=400)
    a = p.parse_args()

    random.seed(0)
    duzenler = collections.defaultdict(list)
    for f in a.train.glob("*/*.jpg"):
        with Image.open(f) as im:
            duzenler[im.size].append(f)

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for boyut, bolgeler in DUZEN_YAZI_BOLGELERI.items():
        dosyalar = duzenler.get(boyut, [])
        if not dosyalar:
            print(f"{boyut}: train içinde yok, atlandı")
            continue
        secim = random.sample(dosyalar, min(a.adet, len(dosyalar)))
        acc = None
        for f in secim:
            g = cv2.cvtColor(goruntu_oku(f), cv2.COLOR_BGR2GRAY)
            e = (cv2.morphologyEx(g, cv2.MORPH_GRADIENT, k3) > 70).astype(np.float32)
            acc = e if acc is None else acc + e
        sik = acc / len(secim)
        vis = cv2.cvtColor((np.clip(sik * 2.5, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for x0, y0, x1, y1 in bolgeler:
            cv2.rectangle(vis, (x0 - YAZI_PAYI, y0 - YAZI_PAYI), (x1 + YAZI_PAYI, y1 + YAZI_PAYI),
                          (0, 0, 255), max(1, boyut[0] // 640))
        goruntu_yaz(a.cikti / f"yazi_haritasi_{boyut[0]}x{boyut[1]}.png", vis)
        print(f"{boyut}: {len(secim)} görüntü -> {a.cikti}")


if __name__ == "__main__":
    main()
