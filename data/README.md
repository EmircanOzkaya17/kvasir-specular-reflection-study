# Veri

Görüntüler bu depoda **yoktur** (Kvasir v2 kullanım koşulları ve boyut: işlenmemiş kol ~4,8 GB, işlenmiş kol
~7,3 GB). Depoda yalnızca bölmeyi ve ön işlemeyi birebir yeniden üretmek için gereken meta veriler bulunur.

| Dosya | İçerik |
|---|---|
| `split_manifest.csv` | 8.000 görüntünün her biri için `rel_path, class, split, group_id, group_size, phash` |
| `split_info.json` | Bölme yöntemi, oranlar (70/15/15), tohum (0), pHash eşikleri, bölüm × sınıf sayıları, manifestin SHA-256 özeti |
| `islem_kaydi.csv` | Parlama giderme kaydı: her görüntü için ekran düzeni (720×576 / 1280×1024 / 1920×1072), parlama çekirdeği % ve onarım maskesi % |
| `bolmeyi_uygula.py` | Resmi Kvasir v2 indirmesini bu manifeste göre `train/val/test` klasörlerine kopyalar |

## Veriyi hazırlama

1. **Kvasir v2'yi indirin** (resmi sayfa: <https://datasets.simula.no/kvasir/>, `kvasir-dataset-v2.zip`) ve
   `data/kvasir-dataset-v2/` altına açın. Beklenen düzen: `data/kvasir-dataset-v2/<sınıf>/<dosya>.jpg`
   (8 sınıf klasörü, toplam 8.000 görüntü).

2. **Bölmeyi uygulayın** (depo kökünden):

   ```powershell
   python data/bolmeyi_uygula.py --kaynak data/kvasir-dataset-v2 --hedef data/kvasir_split
   ```

   Betik önce manifestin SHA-256 özetini `split_info.json` ile karşılaştırır, kaynakta 8.000 dosyanın hepsinin
   bulunduğunu ve bölüm × sınıf sayılarını denetler, sonra kopyalar. `--kuru` ile yalnızca denetim yapılır.
   Sonuç: `data/kvasir_split/{train,val,test}/<sınıf>/<dosya>.jpg` (train 5.599 · val 1.201 · test 1.200).

3. **Parlaması giderilmiş kolu üretin** (bkz. [`../preprocessing/README.md`](../preprocessing/README.md)):

   ```powershell
   python preprocessing/parlama_giderme.py tum-veri --girdi data/kvasir_split --cikti data/islenmis_split
   ```

   Sonuç: `data/islenmis_split/{train,val,test}/<sınıf>/<dosya>.png` (aynı dosya adları, kayıpsız PNG).
   Üretilen `islem_kaydi.csv` bu klasördeki kopyayla aynı olmalıdır.

## Bölme neden güvenilir?

- **Yakın kopyalar aynı bölümde:** Bütün görüntülerin pHash'i çıkarıldı; Hamming uzaklığı ≤ 4 olan 155 aday çift,
  ekran yazılarının etkisini dışlamak için merkez kırpımı üzerinde ikinci kez karşılaştırıldı (42 çift doğrulandı).
  Oluşan 40 grup (81 görüntü) bütün olarak tek bir bölüme atandı.
- **Katmanlı:** Her bölümde sınıflar eşit (test: sınıf başına 150).
- **İki kol aynı bölmeyi kullanır:** Bir görüntü işlenmemiş ve işlenmiş kolda aynı bölümdedir; kollar arasındaki
  tek fark ön işlemedir.
- **Test seti yalnızca son değerlendirmede** kullanıldı; hiperparametre araması, aday ve epoch seçimi doğrulama
  bölümüne bakar.
- Bilinen tek tuhaflık: aynı görüntü orijinal veri setinde hem `dyed-lifted-polyps` hem `dyed-resection-margins`
  sınıfında bulunuyor (`split_info.json → birden_cok_sinifli`); iki kopya aynı bölüme atandı.

## Atıf

Kvasir v2 kullanan çalışmalar veri setinin yayınına atıf vermelidir:

> Pogorelov, K. ve ark. *KVASIR: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease
> Detection.* Proceedings of the 8th ACM Multimedia Systems Conference (MMSys), 2017.
