# ConvNeXt V2 Tiny (`convnextv2_tiny.fcmae_ft_in22k_in1k`) · Kvasir v2 parlama giderme deneyi

Kvasir v2 endoskopi görüntülerinde tek etiketli, çok sınıflı sınıflandırma. Araştırma sorusu:
parlama (speküler yansıma) gidermenin başarımı nasıl değiştirdiği. Model iki veri kolunda eğitilir:
**original** ve **processed** (parlaması çevrimdışı giderilmiş, paralel klasör). Birincil metrik
**macro-F1**. Hiperparametre araması yoktur; bütün değerler `config.yaml`'dan elle verilir.

Aynı deney dört modelle, dört ayrı klasörde yürütülür. Bu klasör yalnızca
`convnextv2_tiny.fcmae_ft_in22k_in1k` içindir ve diğer klasörlerden dosya okumaz. `config.yaml`
içindeki ortak bloklar (`data`, `input`, `augment`, `train`) dört klasörde aynı şema ve aynı değerlerle
tutulur; yalnızca `model` bloğu farklıdır. `common_config_hash` bu eşitliği doğrulamak içindir.

**Aşama 2.1:** proje kurulumu, `config.yaml`, veri akışı, model fabrikası ve tek komutla kurulum kontrolü.
**Aşama 2.2:** eğitim ve doğrulama akışı (`scripts/train.py --step smoke | train`): tam ince ayar, AdamW +
kosinüs + ısınma, label smoothing, gradyan kırpma, bf16 autocast, erken durdurma, checkpoint. Test seti bu
aşamada hiç yüklenmez. **Aşama 2.3:** test ve raporlama (`scripts/test.py`): her çalışmanın `best.pt` dosyası
kendi kolunun test setinde **bir kez** değerlendirilir; sonuçlar dört projede ortak şemaya (`results/`) yazılır.
Parlama giderme kodu yazılmaz.

---

## Kurallar (sonraki iki aşamada da geçerli)

1. **Veri bölmesi hazır gelir.** Kod veriyi yeniden bölmez, dosya taşımaz, silmez; yalnızca okur ve
   `outputs/` altına yazar.
2. **Bütün ayarlar bu klasördeki tek `config.yaml` dosyasındadır; kodda sabit değer kalmaz.**
   Komut satırı yalnızca hangi adımın çalışacağını seçer.
3. **Test seti, eğitim ve checkpoint seçimi bitene kadar modele verilmez.** `check_setup.py` test
   klasörünü yalnızca dosya listesi ve sızıntı taraması için okur; ileri geçişler eğitim batch'leriyle yapılır.
4. **Model kimliği aynen korunur.** Kimlik veya ağırlık yüklenemezse kod durur, hatayı ve gereken adımı
   bildirir. Başka modele ya da rastgele başlatmaya yalnızca açık onayla geçilir. Sessiz geri düşüş yoktur
   (CUDA yoksa CPU'ya, bf16 yoksa fp32'ye kendiliğinden geçilmez; hata verilir).

---

## Proje yapısı

```
ConvNeXt/
├── config.yaml              # bütün ayarlar (tek kaynak)
├── requirements.txt         # sabitlenmiş sürümler
├── README.md
├── <model_key>_no_optuna.json  # test.py yazar; modelin bütün test sonuçları tek dosyada
├── src/
│   ├── config.py            # yükleme, doğrulama, çözümleme, common_config_hash, resolved_config.yaml
│   ├── data.py              # etiket eşlemesi, sınıf-klasörü tarama, dönüşümler, Dataset/DataLoader, pHash
│   ├── model.py             # timm.create_model fabrikası, başlık uyarlama, ağırlık aktarımı ve
│   │                        #   drop_path doğrulaması, pretrained_cfg karşılaştırması
│   ├── metrics.py           # macro-F1, doğruluk, sınıf başına F1, karışıklık matrisi (scikit-learn)
│   ├── engine.py            # optimizer/çizelge, bir epoch eğitim, doğrulama, erken durdurma, checkpoint, çalışma döngüsü
│   ├── evaluate.py          # test tahmini, metrikler (+ AUC/AP/log loss/Brier/ECE, ROC/PR eğrileri), CSV yazıcıları
│   ├── report.py            # <model_key>_no_optuna.json ve results/figures/ (model başına test grafikleri)
│   └── utils.py             # tohum, cihaz, AMP türü, JSON, log
├── scripts/
│   ├── check_setup.py       # tek komutla kurulum kontrolü -> outputs/setup_check.json
│   ├── train.py             # --step smoke | train
│   └── test.py              # test ve raporlama -> results/
├── results/                 # test çıktıları (ortak şema; git dışı)
│   ├── runs.csv, summary.csv, test_metrics_summary.csv, label_map.json, resolved_config.yaml, test_report.json
│   ├── figures/<kol>/       # 01..07_*.png model başına test grafikleri
│   └── <run_id>/            # metrics.json, per_class.csv, confusion_matrix.csv, predictions.csv
└── outputs/                 # koşturmalarda oluşur (git dışı)
    ├── label_map.json
    ├── setup_check.json
    ├── resolved_config.yaml
    ├── leak_check_pairs.csv                 # yalnızca bulgu varsa
    ├── _smoke/<kol>/seed<tohum>/            # smoke çalışmaları + _smoke/smoke_summary.json
    └── fold<fold_id>/
        ├── <kol>/seed<tohum>/               # resolved_config.yaml, train_log.csv, best.pt, last.pt, run_summary.json
        └── training_complete.json           # bütün çalışmalar bitince
```

---

## Kurulum (Windows PowerShell, Python 3.11)

PyTorch'u CUDA sürümünüze uygun dizinden kurun, sonra geri kalanı `requirements.txt` ile:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

```bash
pip install -r requirements.txt
```

Sabitlenen sürümler: torch 2.5.1 (+cu121), torchvision 0.20.1, **timm 1.0.31**, scikit-learn 1.9.1,
PyYAML 6.0.3, ImageHash 4.3.2, numpy 2.4.3, pillow 12.1.1 (+ huggingface_hub 2.4.0, safetensors 0.8.0,
scipy 1.17.1, PyWavelets 1.9.0). Dört klasörde aynı sürümler kullanılır (timm en az 1.0.20 olmalıdır).

Ağırlıklar ilk çalıştırmada Hugging Face Hub'dan (`timm/convnextv2_tiny.fcmae_ft_in22k_in1k`,
`model.safetensors`, ~115 MB) indirilir ve HF önbelleğinde (`HF_HOME`) saklanır; sonraki çalıştırmalar
çevrimdışıdır.

---

## Veri yollarını yazma

Beklenen düzen (`data.layout: class_folders`):

```
<bölüm_yolu>/<sınıf_adı>/<görüntü>.jpg
```

İki kol **aynı göreli dosya yollarını** taşımalıdır (`<sınıf>/<dosya>`); `check_setup.py` bunu bölüm
bölüm karşılaştırır. `config.yaml` içinde altı yer tutucuyu doldurun:

```yaml
data:
  train_path: D:/Kvasir/split0/original/train
  val_path:   D:/Kvasir/split0/original/val
  test_path:  D:/Kvasir/split0/original/test
  processed: {train_path: D:/Kvasir/split0/processed/train, val_path: D:/Kvasir/split0/processed/val, test_path: D:/Kvasir/split0/processed/test}
```

- Eğik çizgi kullanın. Boşluk veya Türkçe karakter içeren yolları tırnak içine alın.
- Göreli yollar bu klasöre göre çözülür; `~` ve ortam değişkenleri açılır.
- `<...>` biçiminde kalan, var olmayan veya iki kolda aynı klasörü gösteren yollar tek seferde
  listelenen anlaşılır bir hatayla reddedilir (çıkış kodu 1, `outputs/` oluşturulmaz).
- Sınıf klasörü adları etiket adıdır. Alt klasör aranmaz; gizli dosyalar ve görüntü olmayan dosyalar
  (uzantısı `.png/.jpg/.jpeg` dışındakiler) uyarıyla atlanır.

---

## Komut

```bash
python scripts/check_setup.py
```

Argüman almaz; her şey `config.yaml`'dan okunur. Sırayla şunları yapar ve `outputs/setup_check.json`'a yazar:

| Adım | İçerik | Başarısızlıkta |
|---|---|---|
| config | yükle, doğrula, `common_config_hash`, `outputs/resolved_config.yaml` | dur |
| ortam | timm sürümü, kimlik `timm.list_models(pretrained=True)` içinde mi, cihaz, bf16 desteği | dur (kural 4) |
| veri | etiket eşlemesi (`outputs/label_map.json`), bölüm × sınıf sayıları (iki kol), iki kolda aynı göreli yollar | sorun olarak işaretle |
| model | ağırlıkları indir/yükle, parametre sayısı, sınıflandırıcı katmanı (`head.fc`), eğitilebilirlik, **gövde ağırlıkları ağırlık kartıyla bit düzeyinde aynı mı + başlık yeniden kurulmuş mu**, `drop_path_rate` kabulü, `pretrained_cfg` ile config farkları | dur (kural 4) / sorun |
| ileri geçiş | iki koldan birer eğitim batch'i, bf16 autocast, şekiller ve sonluluk; ek olarak tek geri yayılım (optimizer adımı yok) ile gradyan akışı; aynı tohumla iki kolda aynı örnek sırası | sorun olarak işaretle |
| sızıntı | original kolun train/val/test bölümleri arasında pHash yakın kopya taraması; `outputs/leak_check_pairs.csv` | yalnızca rapor |

Çıkış kodu `0` = bütün kontroller geçti. Sorunlar ve uyarılar hem konsolda hem JSON'da listelenir.
`label_map.json` varsa eğitim klasöründen üretilen eşlemeyle birebir aynı olması istenir; farklıysa hata
verilir ve dosya **elle** kaldırılmalıdır (önceki çalışmalarla karışmasın diye kod silmez).

### Eğitim ve doğrulama

```bash
python scripts/train.py --step smoke
```

```bash
python scripts/train.py --step train
```

Komut satırı yalnızca adımı seçer; başka argüman yoktur. Test bölümü bu betikte **hiç okunmaz**
(yalnızca `train` ve `val` taranır).

- **smoke**: her kol için `smoke` bloğundaki kısa ayarlarla (`epochs`, `max_train_batches`, `max_val_batches`)
  deneme çalıştırması: veri yükleme, eğitim adımı, doğrulama, `best.pt`/`last.pt` kaydı ve `best.pt`'yi boş bir
  iskelete geri yükleyip **aynı doğrulama skorunu** üretme denetlenir. Çıktı `outputs/_smoke/<kol>/seed<tohum>/`,
  özet `outputs/_smoke/smoke_summary.json` (her çalıştırmada üzerine yazılır; CUDA tepe belleği de yazılır).
- **train**: `data.arms × train.seeds` için birer çalışma (varsayılan 2 × 5 = 10), sırayla. **smoke geçmeden
  başlamaz**: `smoke_summary.json` yoksa, başarısızsa veya ortak blokların `common_config_hash` değeri smoke'tan
  beri değişmişse durur ve smoke'u yeniden çalıştırmanızı ister. `run_summary.json` bulunan çalışma atlanır
  (kesinti sonrası aynı komut kalanları sürdürür). Bütün çalışmalar bitince
  `outputs/fold<fold_id>/training_complete.json` yazılır: kol başına doğrulama macro-F1 ortalaması ± std
  (örneklem std, ddof=1), erken duran çalışmalar, işaretlenen çalışmalar, en yüksek CUDA tepe belleği.
- **Kararsızlık**: sonlu olmayan kayıp veya CUDA bellek yetmezliği çalışmayı durdurur, `run_failed.json` yazar ve
  sweep sonlanır. Batch boyutu, çözünürlük veya öğrenme oranı **kendiliğinden değiştirilmez**; karar
  kullanıcıya aittir. Doğrulama macro-F1'i şans düzeyine yakın kalan çalışmalar `run_summary.json` içinde
  `flags` ile işaretlenir (yalnızca rapor).

Her çalışma klasöründe: `resolved_config.yaml`, `train_log.csv` (`epoch, lr, base_lr, train_loss, val_loss,
val_macro_f1, val_accuracy, epoch_seconds`), `best.pt` (doğrulama macro-F1'e göre), `last.pt`,
`run_summary.json` (model key, timm_id, kol, tohum, hiperparametreler, common_config_hash, best_epoch,
val_macro_f1, geri yükleme kontrolü, bayraklar, CUDA tepe belleği). `lr` sütunu epoch sonundaki anlık öğrenme
oranıdır (ısınma ve kosinüs nedeniyle değişir); `base_lr` config'deki `train.lr` değeridir.

**Eğitim tarifi** (hepsi `config.yaml`'dan): tam ince ayar (katman dondurma veya katman bazlı lr yok), AdamW
(bias, LayerNorm ve GRN parametrelerine weight decay yok), adım bazlı doğrusal ısınma + kosinüs çizelge, label
smoothing, gradyan kırpma, bf16 autocast (GradScaler yok; cihaz bf16 desteklemiyorsa hata, fp32'ye geçilmez).
Artırma yalnızca eğitim bölümünde; renk artırması, Mixup ve CutMix kapalı. Her epoch sonunda doğrulama macro-F1;
`best.pt` ve erken durdurma aynı metrikle. Dosya listeleri sıralı ve yükleyici tohumlu olduğundan aynı tohum iki
kolda aynı örnek sırasını verir (`train.py` iki kolun listelerini çalıştırma öncesi karşılaştırır).

### Test ve raporlama

```bash
python scripts/test.py
```

- **Koruma**: `outputs/fold<id>/training_complete.json` yoksa (veya farklı `common_config_hash` ile üretilmişse)
  test reddedilir. Test sonucuna bakılarak hiçbir ayar, checkpoint seçimi veya hiperparametre değiştirilmez.
- Her `(kol, tohum)` için `best.pt` boş iskelete yüklenir (timm_id, hash, kol ve tohum denetlenir) ve model **kendi
  kolunun** test setinde değerlendirilir: original → original test, processed → processed test [VARSAYIM].
  Dönüşüm yalnızca resize + normalizasyon; ileri geçiş eğitimdeki `amp_dtype` ile yapılır.
- Metrikler: **macro-F1 birincil** [DOKÜMAN]; ek olarak accuracy, balanced accuracy, MCC, sınıf başına
  precision/recall/F1/AUC/AP ve karışıklık matrisi; olasılık tabanlı macro ROC-AUC (bire-karşı-hepsi), macro AP,
  log loss, Brier ve ECE (15 eşit genişlikte kutu) [VARSAYIM; birincil karşılaştırmada kullanılmaz].
- `run_id` = `<model_key>_fold<fold_id>_<kol>_seed<tohum>` (örn. `convnextv2_tiny_fold0_original_seed0`).
- **`results/runs.csv`** (çalışma başına bir satır; aynı `run_id` yeniden yazılırsa satır güncellenir). Sütunlar, bu
  sırayla: `run_id, model_key, timm_id, n_params, fold_id, arm, seed, lr, weight_decay, label_smoothing,
  drop_path_rate, batch_size, epochs, common_config_hash, best_epoch, val_macro_f1, test_macro_f1, test_accuracy,
  test_balanced_accuracy, test_mcc, n_test, checkpoint_path, timm_version, torch_version`. Boş hücre yazılmaz;
  eksik değer hata verir.
- **`results/<run_id>/`**: `metrics.json`, `per_class.csv` (class, idx, precision, recall, f1, support, auc, average_precision),
  `confusion_matrix.csv` (satır gerçek, sütun tahmin), `predictions.csv` (rel_path, true_label, true_class,
  pred_label, pred_class, prob_<sınıf>…).
- **`results/summary.csv`**: sütunlar `arm, n_runs, seeds, test_macro_f1_mean, test_macro_f1_std,
  test_accuracy_mean, test_accuracy_std`; kol başına bir satır ve `processed_minus_original` satırı (aynı tohumlar
  eşleştirilerek fark, ort ± std). std örneklem std'sidir (ddof=1).
- `results/label_map.json` ve `results/resolved_config.yaml` kopyaları; `results/test_report.json` eksik
  çalışmaları listeler (eksik varsa çıkış kodu 1, mevcut çalışmalar yine yazılır).
- **`<model_key>_no_optuna.json`** (proje kökünde, ör. `resnet18_no_optuna.json`): modelin optuna'sız test
  sonuçlarının tamamı. Tohum başına bütün metrikler, sınıf başına metrikler, karışıklık matrisleri, ROC/PR eğrileri
  (101 noktalı ortak ızgara), kalibrasyon kutuları, eğitim geçmişi (`train_log.csv`), tahminler ve olasılıklar,
  train/val/test dosya listesi parmak izleri.
- **`results/figures/<kol>/`**: `01_test_metrikleri_tohum`, `02_karisiklik_matrisi`, `03_sinif_basina_metrikler`,
  `04_roc_egrileri`, `05_pr_egrileri`, `06_kalibrasyon`, `07_egitim_egrileri` (.png). Kod `src/report.py`.
  `src/evaluate.py`, `src/report.py` ve `scripts/test.py` üç model klasöründe birebir aynıdır.
- `results/test_metrics_summary.csv`: kol × metrik başına ort ± std, min, maks.

---

## config.yaml referansı

`[DOKÜMAN]` proje dokümanından; `[VARSAYIM]` dokümanda yok, ayarlanabilir (aşağıda "Varsayımlar").

**model** (klasöre özgü tek blok): `key: convnextv2_tiny`, `timm_id: convnextv2_tiny.fcmae_ft_in22k_in1k`,
`pretrained: true`, `create_kwargs: {}` (ek kurulum argümanı beklenmiyor).

**data**: `train_path / val_path / test_path` (original kol), `processed.{train,val,test}_path`,
`arms: [original, processed]`, `fold_id` (hazır bölmenin etiketi; çalışma klasörü adında kullanılır),
`layout: class_folders` [VARSAYIM], `num_workers`, `leak_check: {enabled, phash_max_distance}` [VARSAYIM].

**input**: `size: 224` [DOKÜMAN], `mean/std` ImageNet [DOKÜMAN], `resize_mode` [VARSAYIM]:
`squash` (kırpmasız 224×224, en-boy oranı korunmaz) · `center_crop` (kısa kenar 224, merkezden kırp) ·
`pad` (siyahla kare tamamla, sonra 224×224). Hepsi bicubic + antialias.

**augment** (yalnızca eğitimde, CPU'da) [DOKÜMAN]: `hflip`, `vflip` (true = p 0.5), `rotation_deg`
(0 = kapalı; bilinear, siyah dolgu), `color` (`false` ya da `{brightness, contrast, saturation, hue}`),
`mixup`, `cutmix` (0.0 = kapalı; batch düzeyinde, 2. aşamada eğitim döngüsünde uygulanır).
Sıra: resize → augment → normalizasyon. Doğrulama ve test: resize → normalizasyon.

**train**: `batch_size 64`, `epochs 30`, `optimizer adamw`, `lr 1.0e-4`, `weight_decay 0.05`,
`scheduler cosine`, `warmup_epochs 3`, `label_smoothing 0.1`, `grad_clip_norm 1.0`, `amp_dtype bf16`
[DOKÜMAN]; `wd_exclude_bias_norm true`, `drop_path_rate 0.0`, `early_stopping.patience 5`,
`seeds [0..4]` [VARSAYIM]; `finetune: full` (seçenek: `head`), `early_stopping.metric: val_macro_f1`.
Seçenekler: optimizer `adamw|adam|sgd`, scheduler `cosine|none`, amp_dtype `bf16|fp16|none`,
grad_clip_norm `null`/`0` = kapalı. YAML'da `1e-4` metin sayılır; `1.0e-4` yazın (yükleyici uyarır).

**smoke**: `{epochs, max_train_batches, max_val_batches}` (2. aşama duman testi).
**runtime**: `device: cuda|cuda:N|cpu`, `deterministic`. **output**: `output_root`, `results_root`,
`save_best`, `save_last`.

Tanınmayan anahtar, eksik anahtar, yanlış tür veya aralık dışı değer → bütün sorunlar tek `ConfigError`'da.

---

## Çıktılar ve çalışma klasörü düzeni

- `outputs/label_map.json` — sınıf adı → indeks (original/train, alfabetik). Doğrulama, test ve processed
  kolu aynı eşlemeyi kullanır; eşlemede olmayan sınıf klasörü görülürse hata.
- `outputs/resolved_config.yaml` — çözümlenmiş (mutlak yollu) ayarlar + `common_config_hash` + ortam bilgisi.
  Her çalışma kendi klasörüne bir kopya yazar.
- `outputs/setup_check.json`, `outputs/leak_check_pairs.csv` — kurulum kontrolü raporları.
- Eğitim çalışmaları (2. aşama): `outputs/fold<fold_id>/<kol>/seed<tohum>/`
  (örn. `outputs/fold0/original/seed0/`).

### common_config_hash

`input`, `augment` ve `train` bloklarının YAML'dan okunan ham değerleri kanonik JSON'a çevrilir
(anahtarlar sıralı, boşluksuz, `ensure_ascii`) ve SHA-256 ile özetlenir. Dört klasörde bu üç blok birebir
aynıysa özet aynıdır. Bu şemanın ve değerlerin özeti:

```
441e647f98a0649148e06977e146bae81de9e00b6e1b912dc9552d741c006dc2
```

Diğer klasörlerde `outputs/resolved_config.yaml` içindeki değerle karşılaştırın.

---

## Modele özgü notlar (`convnextv2_tiny.fcmae_ft_in22k_in1k`, timm 1.0.31)

- Mimari: timm `ConvNeXt` sınıfı (V2: GRN'li bloklar), derinlikler 3-3-9-3 = 18 blok, kanal 96-192-384-768.
  Ağırlık kartı: FCMAE ön eğitimi → ImageNet-22k → ImageNet-1k ince ayarı, 224 px.
- Parametre: **27.872.648** (8 sınıflı başlıkla), hepsi eğitilebilir (`finetune: full`).
- Sınıflandırıcı katman: **`head.fc`** → `Linear(768, num_classes)`. Ağırlık yüklenirken `head.fc.weight/bias`
  eksik bildirilir; bu beklenen durumdur (başlık yeniden kurulur). `head.norm` (LayerNorm) gövdeye aittir ve
  pretrained gelir.
- **Ağırlık aktarımı doğrulaması** (`verify_pretrained_transfer`): aynı kimlik ağırlık kartı sınıf sayısıyla
  (1000) ikinci kez kurulur ve state_dict'ler karşılaştırılır. Bu makinede: gövdenin **198 tensörü bit
  düzeyinde aynı**; başlık şekli `[8, 768]` vs `[1000, 768]`, ağırlık std ≈ 0,0197 (trunc_normal 0,02),
  bias sıfır → başlık **yeniden kurulmuş**.
- `drop_path_rate` kabul edilir: kurucu imzasında var; sonda 0.1 ile kurulan deneme modelinde **17/18**
  blokta `DropPath` etkin (oranlar bloklar boyunca 0'dan doğrusal artar; ilk blok 0 alır ve Identity olur).
  Eğitimde config değeri (0.0) kullanılır.
- `create_kwargs` boş kalır.
- **pretrained_cfg ile config farkları** (yalnızca rapor, değiştirilmez):
  - `test_input_size` 3×288×288 öneriliyor → girdi **224 px** kalır (proje kararı).
  - `crop_pct` 0.875 (merkez kırpma) → bizde kırpma yok (`squash`, etkin crop_pct 1.0).
  - `input_size` 224, `mean/std` ImageNet, `interpolation` bicubic, `test_crop_pct` 1.0 → config ile **aynı**.
- `wd_exclude_bias_norm: true` ConvNeXt V2'de LayerNorm ağırlık/bias'ını ve GRN gamma/beta'sını
  (tek boyutlu parametreler) weight decay dışında tutar (2. aşama).
- **Bellek (bu makinede, RTX 4060 Laptop 8,19 GB):** batch 64 × 224 px, bf16 autocast ile tek eğitim adımı
  (ileri + geri yayılım) için CUDA tepe belleği **7,48 GB**; AdamW durumlarıyla eğitimde (smoke) **7,60 GB**
  ölçüldü ve sığdı. ResNet-18'e göre çok daha yüksektir; pay ~0,6 GB'dır. Başka bir GPU işlemi (tarayıcı,
  ikinci eğitim) aynı anda çalışırsa bellek yetmezliği beklenir. Batch boyutu **kendiliğinden
  değiştirilmez** (ortak blok, dört klasörde aynı olmalı); karar kullanıcıya aittir. Olası seçenekler
  (hepsi açık karar ve dört klasörde aynı değişiklik): gradyan checkpoint'i (`timm` ConvNeXt destekler,
  matematik değişmez) veya daha küçük batch.
- `run_training` geri yükleme kontrolünden önce eğitilen modeli ve optimizer durumlarını serbest bırakır
  (`torch.cuda.empty_cache`), böylece boş iskelet + `best.pt` için ek bellek gerekmez.

---

## Doğrulama durumu (bu makinede)

- Kvasir v2 verisi bu makinede bulunmadığı için `config.yaml` içindeki altı yol yer tutucu olarak bırakıldı.
  Proje klasöründe `python scripts/check_setup.py` altı yer tutucuyu tek hatada listeleyip çıkış kodu 1 ile
  durur; `outputs/` oluşturulmaz (tasarlanan davranış).
- Boru hattının tamamı, Kvasir v2'nin 8 sınıf adını taşıyan **sentetik** bir veri kümesiyle (kol başına
  train 80 / val 25 / test 24 görüntü, 320×256 JPEG, processed kol aynı dosya adlarıyla; sızıntı tarayıcısını
  sınamak için bir eğitim görüntüsünün birebir kopyası farklı adla val'e konuldu) proje klasörünün geçici bir
  kopyasında çalıştırıldı ve **bütün bölümler geçti** (çıkış kodu 0): kimlik bulundu, ağırlıklar yüklendi,
  girdi `[64, 3, 224, 224]`, çıktı `[64, 8]` (bf16), değerler sonlu, gradyanlar sonlu, iki kolda aynı örnek
  sırası, sızıntı taraması 1 çift (bilinçli kopya, uzaklık 0). Bu çıktılar proje klasörüne alınmadı.
- Gerçek veri yolları doldurulduktan sonra `check_setup.py` yeniden çalıştırılmalı; sızıntı taraması
  bulguları o zaman gerçek veriye ait olur.
- **Aşama 2.2 (sentetik veri, aynı kopya):** `--step smoke` iki kolda geçti; `best.pt` geri yüklenince aynı
  doğrulama skoru (macro-F1 1e-6, kayıp 1e-4 tolerans) üretildi; CUDA tepe belleği 7,60 GB. `train.lr`
  2.0e-4 yapılıp smoke yeniden çalıştırıldığında `train_log.csv` içinde `base_lr 0.0002` ve `lr 0.0002`
  görüldü, sonra değer geri alındı (ortak-blok özeti değiştiği için o smoke ayrı bir kopyada yapıldı).
  `--step train`: 10/10 çalışma tamamlandı, `training_complete.json` yazıldı. Doğrulama macro-F1
  (tohumlar üzerinden ort ± std): original 0,816 ± 0,074, processed 0,848 ± 0,073; 9 çalışma erken durdu
  (sabır 5), bayrak yok. processed/seed0'ın ilk epoch'u 1466 s sürdü (işçi başlatmada bir kerelik takılma;
  sonraki epoch'lar 2-3 s). Sentetik veri olduğundan bu sayıların bilimsel anlamı yoktur.
- **Aşama 2.3 (sentetik veri):** `test.py` iki kez çalıştırıldı; `runs.csv` 10 satır, boş hücre yok, ikinci
  çalıştırmada satır sayısı değişmedi (10). Örnek `summary.csv`: original 0,783 ± 0,105, processed
  0,772 ± 0,151, processed − original −0,012 ± 0,166 (test seti 24 görüntü; yalnızca şema doğrulaması).
  Çıkış kodu 0, eksik çalışma yok.

---

## Varsayımlar

Dokümanda yer almayan, ayarlanabilir bırakılan kararlar:

1. **Veri düzeni** `class_folders`: `<yol>/<sınıf_adı>/<görüntü>`; alt klasör aranmaz.
2. **Sızıntı taraması**: 64 bit pHash (`imagehash.phash`), Hamming eşiği `phash_max_distance: 4`;
   yalnızca original kolda ve yalnızca bölümler arası (train–val, train–test, val–test). Rapor üretir,
   veriye dokunmaz. Kararı (çifti çıkarma/bırakma) kullanıcı verir.
3. **Yeniden boyutlandırma** `squash`: kırpmasız 224×224, bicubic, antialias. Alternatifler
   `center_crop`, `pad`. Interpolasyon resize_mode tanımının parçasıdır (ayrı anahtar değildir).
4. **Augment ayrıntıları**: flip olasılığı 0.5; döndürme bilinear, siyah dolgu; augment, resize'dan
   sonra 224×224 görüntüde uygulanır (doküman sırası: resize → augment → normalizasyon).
5. **`color`** kapalı; açılacaksa büyüklükler config'de eşleme olarak verilir (`true` kabul edilmez).
6. **mixup/cutmix** 0.0 = kapalı; batch düzeyinde eğitim döngüsünde (2. aşama) uygulanır.
7. **`wd_exclude_bias_norm: true`**: bias ve tek boyutlu parametrelere (LayerNorm, GRN gamma/beta) weight
   decay 0 (2. aşama).
8. **`drop_path_rate: 0.0`** (stokastik derinlik kapalı; ConvNeXt V2 kabul eder, istenirse açılabilir).
9. **Erken durdurma** `val_macro_f1`, sabır 5; `patience: 0` kapalı anlamına gelir (2. aşama).
10. **Tohumlar** `[0, 1, 2, 3, 4]` (5 tekrar).
11. **Determinizm**: cuDNN deterministic + benchmark kapalı, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
    `torch.use_deterministic_algorithms(True, warn_only=True)`. Deterministik çekirdeği olmayan işlemler
    (ör. CUDA'da adaptive_avg_pool2d geri yayılımı; ConvNeXt başlığı kullanır) hata yerine bir kez uyarı
    verir; CUDA'da bit düzeyinde eşitlik garanti edilmez.
12. **Görüntü dosyası tanımı**: `.png/.jpg/.jpeg` (dosya biçimi kümesi, hiperparametre değil). Gizli dosyalar
    ve diğer uzantılar uyarıyla atlanır.
13. **Etiket eşlemesi** kod noktası (ASCII) sırasıyla alfabetiktir; `label_map.json` donuk sözleşmedir,
    uyuşmazlıkta kod silmez, hata verir.
14. Eşlemede olan ama val/test'te klasörü olmayan sınıf **uyarı**, train'de olmayan sınıf **sorun** sayılır.
15. **İleri geçiş kontrolü** eval kipi + `no_grad` + autocast ile yapılır; ek olarak tek bir geri yayılım
    (optimizer adımı yok) gradyanların akıp sonlu kaldığını doğrular. Bu eğitim değildir.
16. **Ağırlık aktarımı doğrulaması** için aynı kimlik ağırlık kartı sınıf sayısıyla ikinci kez kurulur
    (önbellekten; ek indirme yok) ve yalnızca karşılaştırma için kullanılır.
17. Tek `batch_size` eğitim ve değerlendirme yükleyicileri için ortaktır.
18. **AMP**: `bf16` GPU tarafından desteklenmiyorsa hata; `fp16` veya `none` config'de açıkça seçilir.
19. **`finetune`**: `full` (hepsi) veya `head` (yalnızca sınıflandırıcı).
20. **DataLoader**: `shuffle` yalnızca eğitimde, tohumlu `torch.Generator`, `worker_init_fn` ile işçi tohumu,
    `drop_last: false`, `pin_memory` CUDA'da. Dosya listeleri sıralı olduğundan aynı tohum iki kolda aynı
    örnek sırasını verir (`check_setup.py` bunu `same_sample_order_across_arms` ile doğrular).
21. **Sürüm sabitleme**: `requirements.txt` bu makinede doğrulanan sürümleri sabitler (timm 1.0.31).
22. **Windows işçi süreçleri**: `num_workers: 8` ile her yükleyici başlangıcı (spawn) bu makinede ~10 s
    sürer; eğitimde işçiler kalıcıdır, maliyet bir keredir.
23. **Sentetik doğrulama**: gerçek veri yokken boru hattı sentetik veriyle sınandı (yukarıda); gerçek veriyle
    kontrol yeniden çalıştırılır.
24. **Çizelge** adım bazlıdır: `warmup_epochs` boyunca doğrusal ısınma (ilk adımda lr/ısınma_adımı'ndan başlar),
    sonra kosinüs ile **0'a** iner (en düşük lr ayrı anahtar değildir). `scheduler: none` ısınma sonrası sabittir.
    Smoke'ta toplam adım ısınmadan kısaysa ısınma toplam adıma kırpılır.
25. **Doğrulama kaybı** düz çapraz entropidir (label smoothing yok); eğitim kaybı smoothing'li.
26. **`best.pt`** yalnızca doğrulama macro-F1 **kesin** iyileştiğinde yazılır; eşitlikte ilk epoch kalır.
    Geri yükleme kontrolü macro-F1'i 1e-6, kaybı 1e-4 göreli toleransla karşılaştırır.
27. **Şans düzeyi bayrağı**: en iyi doğrulama macro-F1 ≤ 1.5/K (K sınıf sayısı) ise çalışma `flags` ile işaretlenir.
28. **SGD** seçilirse momentum 0.9 + Nesterov kullanılır (proje tarifi AdamW'dir; SGD yalnızca seçenek).
29. **Windows işçi süreçleri (eğitim)**: her çalışma başında eğitim ve doğrulama yükleyicileri `num_workers` işçi
    başlatır; bu makinede ilk epoch ~2 dakika ek süre aldı. Eğitim boyunca işçiler kalıcıdır. `train.py` ağır
    kütüphaneleri fonksiyon içinde içe aktararak işçi maliyetini azaltır.
30. **Checkpoint içeriği**: model + optimizer + çizelge durumu, epoch, doğrulama metrikleri, timm_id, kol, tohum,
    label_map, common_config_hash. Yüklemede timm_id ve hash denetlenir.
31. **Test eşlemesi**: her kol kendi test setinde değerlendirilir (çapraz değerlendirme yok). Ek metrikler
    (accuracy, balanced accuracy, MCC, sınıf başına P/R/F1) yalnızca rapor içindir; birincil karşılaştırma macro-F1.
32. **Test ileri geçişi** eğitimdeki `amp_dtype` (bf16) ile yapılır; softmax olasılıkları float32'de hesaplanır.
33. **`summary.csv` farkı** yalnızca iki kolda da bulunan tohumlar üzerinden hesaplanır; `n_runs` eşleşen tohum
    sayısıdır. `n_params` test anında yüklenen iskeletten sayılır (27.872.648).

---

## Bu aşamalarda yapılmayanlar (bilinçli)

Test; dört model arası birleştirme; parlama giderme; veri bölme; hiperparametre araması, öğrenme oranı
bulucu veya kendiliğinden ayar değiştirme (bellek payı dar olsa bile batch boyutu değiştirilmedi); test
sonucuna göre herhangi bir karar.

---

## Sorun giderme

- **`yer tutucu doldurulmamış: '<TRAIN_PATH>'`** → `config.yaml` içindeki altı yolu yazın.
- **`torch.cuda.is_available() False`** → CUDA'lı PyTorch kurulumunu kontrol edin; CPU'ya geçiş yalnızca
  `runtime.device: cpu` ile ve bilinçli olarak.
- **Ağırlık indirilemiyor** → internet / proxy / `HF_HOME`; isteğe bağlı `HF_TOKEN` hız sınırını yükseltir.
  Rastgele başlatmaya geçiş (`pretrained: false`) yalnızca açık onayla.
- **Windows'ta ilk batch ~10 s sürüyor** → `num_workers: 8` işçi süreçlerinin başlatılması (torch içe
  aktarma). Gerekirse `data.num_workers` düşürülebilir (ortak blok dışındadır, hash'i değiştirmez).
- **HF Hub "symlinks" uyarısı** → zararsızdır (Windows geliştirici modu kapalı); önbellek çalışır.
- **`Mevcut label_map.json ... farklı`** → veri yolu değişti; eski `outputs/label_map.json` dosyasını
  bilinçli olarak kaldırıp yeniden çalıştırın.
- **`smoke geçmeden tam eğitim başlamaz`** veya **`ortak blokları son smoke'tan beri değişti`** →
  `python scripts/train.py --step smoke` çalıştırın, sonra `--step train`.
- **`run_summary.json farklı bir common_config_hash ile üretilmiş`** → aynı `fold<id>` klasöründe farklı
  ayarlarla üretilmiş eski çalışmalar var; onları bilinçli olarak başka bir yere taşıyın.
- **`Test reddedildi: ... training_complete.json yok`** → bütün eğitim çalışmaları bitmeden test yapılmaz;
  `python scripts/train.py --step train` komutunu tamamlayın.
- **İlk epoch dakikalarca sürüyor** → işçi süreçlerinin başlatılması; bir kerelik. Sonraki epoch'lar normal
  hızdaysa sorun yoktur (sentetik koşuda bir çalışmada 24 dk görüldü, geri kalanı ~2 dk).
- **`TrainingUnstable` / `OutOfMemoryError`** → çalışma klasöründe `run_failed.json`; hiçbir ayar değiştirilmedi.
  Bu GPU'da batch 64 için pay ~0,6 GB'dır (yukarıda "Bellek"); başka GPU işlemi açıksa kapatın. Karar sizin:
  config'i değiştirirseniz dört klasörde aynı değişikliği yapın, smoke'u yeniden çalıştırın.
