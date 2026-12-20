# Parlama Giderme — Deney İçin Güvenli Sürüm

Kvasir v2 görüntülerinden parlamaları (specular reflection) giderip, deneyin "işlenmiş" kolunu üretir.
Algoritma, projenin önceki sürümündeki (`codes/process.py`) **Geliştirilmiş Yöntem** ile aynıdır; aşağıdaki
düzeltmeler eklenmiştir.

## Klasör içeriği

| Dosya / klasör | Ne işe yarar |
|---|---|
| `parlama_giderme.py` | Asıl kod. İki komutu var: `tum-veri` (tüm veri setini işler) ve `ornek` (before/after örnekleri) |
| `yazi_bolgesi_haritasi.py` | Ekran yazısı koruma bölgelerinin nasıl belirlendiğini yeniden üretir (isteğe bağlı, rapor için) |
| `belgeler/` | Her ekran düzeni için yazı sıklık haritası; kırmızı çerçeveler = koruma bölgeleri |
| `ornek_ciktilar/` | Her sınıftan 5 örnek, önce (sol) / sonra (sağ) yan yana; `ozet.csv` örneklerin parlama oranları |
| `requirements.txt` | Gerekli paketler |

Depo boyutunu küçük tutmak için `ornek_ciktilar/` altında yalnızca yan yana görseller (`4_yan_yana`) tutulur.
Ayrı `1_before`, `2_after` ve `3_maske` görselleri (**kırmızı** = onarılan alan, **sarı çerçeve** = dokunulmayan
yazı bölgesi) aşağıdaki `ornek` komutuyla yeniden üretilebilir.

## Kurulum

```powershell
pip install -r requirements.txt
```

## Tüm veri setini işlemek

```powershell
python parlama_giderme.py tum-veri --girdi ../data/kvasir_split --cikti ../data/islenmis_split
```

- Girdi kökünde `train/val/test` varsa **yalnızca onlar** işlenir; klasör yapısı (split/sınıf) aynen korunur.
- Çıktı **PNG**'dir (kayıpsız). Dosya adları aynı, uzantı `.png`. `torchvision.datasets.ImageFolder` ikisini de okur.
- Yer: PNG çıktılar yaklaşık **7–8 GB** tutar.
- Süre: geliştirme bilgisayarında görüntü başına 2–4 sn; varsayılan 14 paralel işçiyle 8.000 görüntü ≈ **30–60 dk**.
- Yarıda kesilirse aynı komutu tekrar çalıştırın: var olan çıktılar atlanır, kaldığı yerden devam eder.
  Baştan üretmek için `--uzerine-yaz` ekleyin.
- Bitince **her girdinin bir çıktısı olup olmadığı kontrol edilir**. Eksik/hatalı varsa
  `hatalar.txt` yazılır ve komut "HATA" ile biter. "TAMAM" görmeden deneye geçmeyin.
- `islem_kaydi.csv`: her görüntü için ekran düzeni ve parlama yüzdesi. Analizde ek değişken olarak kullanılabilir
  (ör. "parlaması çok olan görüntülerde fark daha mı büyük?").

> Not: Hem bu komutta hem eğitimde **aynı kökü** kullanın (`train/val/test` klasörlerini doğrudan içeren
> klasör). Bölmenin nasıl hazırlanacağı için bkz. [`../data/README.md`](../data/README.md).

## Örnek before/after üretmek

```powershell
python parlama_giderme.py ornek --girdi ../data/kvasir_split --cikti ornek_ciktilar --adet 5
```

Görüntüler **kopyalanır**; kaynak klasöre hiçbir şey yazılmaz.

## Önceki koda göre yapılan düzeltmeler

1. **Türkçe karakterli yollar.** `cv2.imread` Windows'ta "Ö" içeren yolları okuyamıyor ve eski kod okunamayan
   dosyayı sessizce atlıyordu (bu bilgisayarda boş çıktı klasörü demekti). Artık `np.fromfile + cv2.imdecode`
   kullanılıyor ve her hata raporlanıyor.
2. **Çözünürlükten bağımsızlık.** Alan eşikleri (1–2500 px), çekirdekler ve bulanıklık sigmaları 720×576'ya göre
   sabitti. Artık görüntünün boyutuna göre ölçekleniyor. Eskiden 1280×1024 / 1920×1072 görüntülerdeki
   orta boy parlamalar (ör. `normal-pylorus/05`) hiç işlenmiyordu.
3. **Ekran yazısı koruması.** Eski geniş dikdörtgenler dokunun ~%26–30'unu işlem dışı bırakıyor, 1280×1024 düzenindeki
   tarih/saati ise bozuyordu. Artık veri setindeki 3 düzen (720×576, 1280×1024, 1920×1072) için ayrı, dar bölgeler var;
   yeşil konum kutusu görüntü başına tespit ediliyor. Bu üç düzen dışındaki 7 görüntüde eski geniş bölgeler kullanılır.
4. **Kayıpsız çıktı.** İşlenmiş kol artık ikinci kez JPEG'e sıkıştırılmıyor. (`--bicim jpg` seçilirse, adil karşılaştırma
   için işlenmemiş kolu da aynı kaliteyle yeniden kaydetmek gerekir.)

Ek düzeltme: dokunun siyah çerçeveye değdiği yerdeki parlamalarda, onarım rengi çerçeveye taşıp gri çıkıntı
bırakıyordu. Siyah çerçeve artık onarıma dahil edilmiyor.

## Ölçülen etki (train'den 400 görüntü, sınıf başına 50)

| Düzen | Dokuda işlenmeyen parlama-benzeri piksel (eski → yeni) | Korumada kalan alan (eski → yeni) |
|---|---|---|
| 720×576 | %41 → %30 | %26 → %21* |
| 1280×1024 | %76 → %61 | %30 → %3 |
| 1920×1072 | %75 → %55 | %12 → %2 |

\* 720×576'daki %21'in büyük kısmı yeşil konum kutusunun kendisi (opak; altında doku görünmüyor).

Kalan "işlenmeyen" pikseller büyük ölçüde **küçük parlama lekesi değil, kameraya çok yakın soluk mukozanın geniş
aşırı pozlanmış alanları** (özellikle 1280×1024 düzenindeki özofajit/pilor görüntüleri). Yöntem bunlara bilerek
dokunmaz; bu kadar büyük alanı doldurmak dokuyu uydurmak olur.

## Raporda belirtilmesi önerilen sınırlılıklar

- Yöntem nokta ve orta boy parlamaları giderir; geniş aşırı pozlanmış alanlar olduğu gibi kalır.
- Beyaz renkli patolojik bulgular (ülseratif kolitteki fibrin/eksüda, özofajitteki beyaz erozyonlar) eşik
  kriterlerini kısmen sağlayabilir ve yumuşatılabilir. İşlenmiş kolda bu sınıflarda performans düşerse
  olası nedenlerden biri budur.
- Görüntü boyutları sınıflarla ilişkili (1280×1024 neredeyse yalnızca özofajit, pilor ve z-çizgisinde).
  Parametreler artık ölçekli olsa da, sonuçları sınıf bazında raporlamak yorumu kolaylaştırır.
