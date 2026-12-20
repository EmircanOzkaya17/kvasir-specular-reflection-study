# ConvNeXt V2-Tiny (`convnextv2_tiny.fcmae_ft_in22k_in1k`) · Kvasir v2 · Aşama 2: Optuna ile hiperparametre araması

Kvasir v2 (8 sınıf endoskopi görüntüsü) üzerinde üç önceden eğitilmiş model (ResNet-18, ConvNeXt V2-Tiny,
DeiT III-Small) adil biçimde karşılaştırılır. **Aşama 1** (Optuna'sız, sabit hiperparametre) tamamlandı ve
`Resnet-18`, `ConvNeXt`, `DeiT III Small` klasörlerinde durur; bu klasör onlara dokunmaz.

**Aşama 2**'de her modelin dört hiperparametresi (`lr`, `weight_decay`, `label_smoothing`, `drop_path_rate`)
Optuna ile aranır. Arama uzayı, arama yöntemi ve bütçe (deneme sayısı × epoch) üç modelde **birebir aynıdır**.
Bulunan en iyi ayarlarla model tam bütçede (100 epoch) yeniden eğitilir; yalnızca kazanan test setinde
**bir kez** değerlendirilir. Birincil metrik **macro-F1**.

Bu klasör ConvNeXt V2-Tiny uygulamasıdır. Referans uygulama `Resnet-18 Optuna`'nın aynısıdır; **tek fark
modeldir** (`config.yaml`'ın `model` bloğu, `src/model.py`, `scripts/check_setup.py`, bu README). Diğer iki klasör:
`Resnet-18 Optuna` (referans), `DeiT III Small Optuna`.

| Prompt | İçerik | Durum |
|---|---|---|
| 1/3 | kurulum (referanstan): aşama 1 `ConvNeXt` kopyası (`scripts/train.py` yok), paylaşılan 12 dosya referanstan byte düzeyinde, `config.yaml` (yalnızca `model` bloğu farklı), `src/model.py` (aşama 1'deki gibi), `check_setup.py` (Optuna kontrolleri + bellek ölçümü) | tamam |
| 2/3 | arama hattının bu modelde doğrulanması: smoke (gerçek bölme, sınırlı batch), modele özgü kontroller (`check_setup.py`: drop_path uçları, weight_decay → AdamW grupları, lr 1e-3 kararlılığı, AdamW ile tepe bellek), unstable / OOM yollarının taklidi, 4 deneme × 2 epoch arama + kesinti/devam + rapor (geçici kopyada). Paylaşılan dosyalarda değişiklik gerekmedi | tamam |
| 3/3 | son eğitim ve test doğrulaması: geçici kopyada uçtan uca smoke → search → final (yarıda kesilip sürdürüldü) → test; `convnextv2_tiny_optuna.json` anahtar ağacı referansın `resnet18_optuna.json`'ıyla aynı; 01–07 ve 08–12 grafikleri kontrol edildi. Paylaşılan dosyalarda değişiklik gerekmedi | tamam |

---

## Kurallar (aşama 1'den devam)

1. **Veri bölmesi hazır gelir.** Kod veriyi yeniden bölmez, dosya taşımaz, silmez; yalnızca okur.
2. **Bütün ayarlar bu klasördeki tek `config.yaml` dosyasındadır; kodda sabit değer kalmaz.** Sessiz geri düşüş
   yoktur (CUDA yoksa CPU'ya, bf16 yoksa fp32'ye kendiliğinden geçilmez; hata verilir).
3. **Test seti, son eğitim bitip kazanan seçilene kadar hiçbir modele verilmez.** Aramada test hiç kullanılmaz.
4. **Model kimliği aynen korunur.** Kimlik veya ağırlık yüklenemezse `ModelError`; başka modele ya da rastgele
   başlatmaya geçilmez.
5. **Hiçbir hata durumunda** batch boyutu, çözünürlük veya öğrenme oranı kendiliğinden değiştirilmez.

---

## Sabit spesifikasyon (üç modelde aynı)

**Veri.** Tek, sabit bölme: `kvasir_split/{train,val,test}/<sınıf>/<görüntü>`; train 5599, val 1201, test 1200
görüntü. Bölme depo kökündeki `data/split_manifest.csv` ile tanımlıdır. `data.arms: [original]`,
`fold_id: 0`; etiket eşlemesi train klasöründeki sınıf adlarından alfabetik (aşama 1 ile aynı). Veri yolları
`config.yaml`'da yer tutucu kalır (Colab'da doldurulur).

**Model kaynağı.** `timm==1.0.31`;
`timm.create_model("<timm_id>", pretrained=True, num_classes=8, drop_path_rate=<değer>)`. Ağırlıklar Hugging Face
Hub'daki `timm/<timm_id>` deposundan gelir (aşama 1 ile aynı kaynak ve kimlik).

**Sabit eğitim tarifi (aşama 1 ile aynı).** 224×224 squash (bicubic, antialias), ImageNet mean/std, veri artırma
yok · batch 64 · AdamW, bias ve 1-boyutlu parametrelere weight decay 0 · adım bazlı doğrusal ısınma
(`train.warmup_epochs = 3`) + kosinüs (lr → 0) · gradyan kırpma 1.0 · bf16 autocast (GradScaler yok) · tam ince
ayar · tohum 0 · `runtime.deterministic: true`. Eğitim kaybı label smoothing'li çapraz entropi, doğrulama kaybı
düz çapraz entropi; her epoch sonunda doğrulama macro-F1.

**Arama uzayı** (4 parametre; her biri `train` bloğundaki aynı adlı değerin yerine geçer; suggest sırası kodda
sabit):

| # | parametre | alt | üst | ölçek |
|---|---|---|---|---|
| 1 | `lr` | 1e-5 | 1e-3 | log |
| 2 | `weight_decay` | 1e-6 | 1e-1 | log |
| 3 | `label_smoothing` | 0.0 | 0.2 | doğrusal |
| 4 | `drop_path_rate` | 0.0 | 0.3 | doğrusal |

**Arama yöntemi.**
- İlk `sampler.n_startup_trials` (10) yapılandırma, study oluşturulurken `optuna.samplers.RandomSampler(seed=sampler.seed)`
  ile bellekte geçici bir study'de aynı uzay ve aynı sırayla üretilir ve `study.enqueue_trial` ile kuyruğa alınır.
  İlk 10 deneme üç modelde birebir aynı yapılandırmalardır ve oturum kopsa bile değişmez (kuyruk depolamada saklanır).
- Sonrası: `TPESampler(seed=sampler.seed + depolamadaki deneme sayısı, multivariate=True, n_startup_trials=10)`.
  Tohum her süreç başlangıcında kaydırılır (kesintiden sonra aynı öneriler tekrarlanmaz); kullanılan tohum
  `study.user_attrs`'a oturum oturum yazılır.
- `PatientPruner(MedianPruner(n_startup_trials=5, n_warmup_steps=3), patience=2)`; `direction: maximize`; `n_jobs 1`.

**Bütçe ve hedef.** 30 deneme (COMPLETE + PRUNED sayılır; FAIL sayılmaz ve yeniden denenir). Her deneme 15 epoch;
kosinüs 15 epoch'a göre, ısınma 3 epoch; erken durdurma yok (yalnızca budama); her denemede tohum 0. Hedef değer:
deneme boyunca doğrulama macro-F1'inin en iyi değeri; her epoch sonunda o ana kadarki en iyi değer
`trial.report(değer, step=epoch)` ile bildirilir (epoch 1'den başlar).

**Son eğitim.** En iyi 3 COMPLETE deneme tam tarifle 100 epoch (`train.epochs`) yeniden eğitilir, tohum 0, erken
durdurma kapalı (`train.early_stopping.patience = 0`). Her adayın `best.pt`'si aşama 1 kuralıyla seçilir: doğrulama
macro-F1'i en yüksek epoch (`engine.SELECTION_METRIC = "val_macro_f1"`; eşitlikte ilk ulaşılan epoch). Kazanan:
tam bütçede en yüksek doğrulama macro-F1; eşitlikte daha yüksek arama değeri, o da eşitse küçük deneme numarası.
Yalnızca kazanan test setinde bir kez değerlendirilir.

---

## Paylaşılan ve modele özgü dosyalar

Adillik için şu dosyalar üç Optuna klasöründe **byte düzeyinde aynıdır** (modele özgü hiçbir şey içermez):

```
src/config.py  src/data.py  src/engine.py  src/metrics.py  src/evaluate.py  src/report.py  src/utils.py
src/search.py  src/optuna_report.py  scripts/tune.py  scripts/test.py  requirements.txt
```

Modele özgü olanlar yalnızca: `config.yaml`'ın `model` bloğu (ve dosya başındaki model adı yorumu), `src/model.py`,
`scripts/check_setup.py`, `README.md` (ve paket açıklaması `src/__init__.py`). Karşılaştırma için her klasörde aşağıdaki komutu çalıştırıp çıktıyı
README'nin sonundaki [MD5 listesiyle](#paylaşılan-dosyaların-md5-özetleri) karşılaştırın:

```powershell
Get-FileHash src/config.py, src/data.py, src/engine.py, src/metrics.py, src/evaluate.py, src/report.py, src/utils.py, src/search.py, src/optuna_report.py, scripts/tune.py, scripts/test.py, requirements.txt -Algorithm MD5
```

---

## Proje yapısı

```
ConvNeXt Optuna/
├── config.yaml              # bütün ayarlar (tek kaynak); yalnızca model bloğu klasöre özgü
├── requirements.txt         # sabitlenmiş sürümler (optuna 4.9.0 dahil)            [paylaşılan]
├── README.md                                                                        [modele özgü]
├── src/
│   ├── config.py            # yükleme, doğrulama (optuna bloğu dahil), common_config_hash,
│   │                        # search_settings_hash, override_train, resolved_config.yaml   [paylaşılan]
│   ├── data.py              # etiket eşlemesi, tarama, dönüşümler, Dataset/DataLoader, pHash   [paylaşılan]
│   ├── engine.py            # optimizer/çizelge, epoch döngüleri, checkpoint, run_training
│   │                        # (epoch_callback, save_checkpoints)                        [paylaşılan]
│   ├── search.py            # arama uzayı, sampler/pruner, objective, SQLite depolama, yedek, devam [paylaşılan]
│   ├── optuna_report.py     # arama raporu (08-11), son eğitim seçimi (12), <model>_optuna.json   [paylaşılan]
│   ├── metrics.py, evaluate.py, report.py, utils.py                                   [paylaşılan]
│   └── model.py             # timm fabrikası, verify_pretrained_transfer, DropPath kontrolleri [modele özgü]
├── scripts/
│   ├── check_setup.py       # tek komutla kurulum kontrolü -> outputs/setup_check.json  [modele özgü]
│   ├── tune.py              # --step smoke | search | report | final                    [paylaşılan]
│   └── test.py              # yalnızca seçilen adayın tek test değerlendirmesi           [paylaşılan]
├── convnextv2_tiny_optuna.json  # test.py çıktısı: seçilen modelin bütün test sonuçları + optuna bölümü
├── results/                 # test.py ve rapor çıktıları
│   ├── runs.csv, summary.csv, test_metrics_summary.csv, test_report.json, label_map.json, resolved_config.yaml
│   ├── convnextv2_tiny_fold0_original_seed0/   # metrics.json, per_class.csv, confusion_matrix.csv, predictions.csv
│   ├── figures/original/    # 01..07_*.png (src/report.py, aşama 1 ile aynı)
│   └── optuna/              # trials.csv, study_summary.json, 08..12_*.png
└── outputs/                 # koşturmalarda oluşur (git dışı)
    ├── label_map.json, setup_check.json, resolved_config.yaml, leak_check_pairs.csv
    ├── fold0/final_selection.json         # son eğitim adayları, seçilen aday, seçim kuralı, hash'ler
    ├── fold0/original/final/rank<k>_trial<NNN>/   # best.pt, last.pt, train_log.csv, run_summary.json, resolved_config.yaml
    ├── _smoke/optuna/       # smoke study'si (<study adı>.db) ve trials/; _smoke/optuna_smoke_summary.json
    └── optuna/              # output.optuna_dir
        ├── <study adı>.db   # SQLite study (optuna_work_dir null ise çalışma dosyası, değilse yedeği)
        └── trials/trial_<NNN>/   # resolved_config.yaml, train_log.csv, run_summary.json (ağırlık dosyası yok)
```

Study adı `<model.key>_<search_settings_hash[:8]>` (ör. `convnextv2_tiny_59a58865`).

Aşama 1'deki `scripts/train.py` bu klasörde yoktur (sabit hiperparametreli eğitim yapılmaz); yerini
`scripts/tune.py` (arama ve son eğitim) alır.

---

## Kurulum (Python 3.11)

```powershell
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

```powershell
pip install -r requirements.txt
```

Sabitlenen sürümler aşama 1 ile aynıdır; ek olarak **optuna 4.9.0**. Ağırlıklar ilk çalıştırmada Hugging Face
Hub'dan (`timm/convnextv2_tiny.fcmae_ft_in22k_in1k`, `model.safetensors`, ~115 MB) indirilir ve HF önbelleğinde (`HF_HOME`) saklanır.

---

## Tam akış

```powershell
python scripts/check_setup.py
```

```powershell
python scripts/tune.py --step smoke
```

```powershell
python scripts/tune.py --step search
```

```powershell
python scripts/tune.py --step final
```

```powershell
python scripts/test.py
```

Hiçbir komut argüman almaz (yalnızca `--step`); bütün ayarlar `config.yaml`'dadır. Her adım bir öncekinin bittiğini ve
`common_config_hash` / `search_settings_hash` değerlerinin aynı olduğunu denetler; değilse başlamaz.

| Adım | Ne yapar | Çıktılar | Kesintide |
|---|---|---|---|
| `check_setup.py` | config, ortam, veri, model, ileri geçiş, sızıntı, arama ve bellek kontrolleri | `outputs/setup_check.json`, `outputs/resolved_config.yaml`, `outputs/label_map.json` | yeniden çalıştırın (yan etkisiz) |
| `tune.py --step smoke` | ayrı bir smoke study'siyle 3 kısa deneme; depolama, yedek ve parametre aktarımı denetimleri | `outputs/_smoke/optuna_smoke_summary.json`, `outputs/_smoke/optuna/` | yeniden çalıştırın (her seferinde temiz başlar) |
| `tune.py --step search` | 30 deneme × 15 epoch (budamalı), sonunda rapor | `outputs/optuna/<study>.db`, `outputs/optuna/trials/`, `results/optuna/` (08–11) | aynı komut: yarım deneme FAIL olur, aynı parametrelerle yeniden kuyruğa alınır; bütçe doluysa yalnızca rapor |
| `tune.py --step final` | değere göre ilk 3 COMPLETE deneme × 100 epoch, seçim | `outputs/fold0/original/final/rank<k>_trial<NNN>/`, `outputs/fold0/final_selection.json`, `results/optuna/12_son_egitim_top3.png` | aynı komut: bitmiş adaylar atlanır; yarım kalan aday baştan (epoch 1) eğitilir |
| `test.py` | yalnızca seçilen adayın `best.pt`'si test setinde bir kez | `convnextv2_tiny_optuna.json`, `results/` (runs.csv, run klasörü, summary, figures 01–07) | yeniden çalıştırın (aynı sonucu yeniden yazar; runs.csv'de satır çoğalmaz) |

`--step report` herhangi bir anda (arama sürerken de) `results/optuna/` raporunu yeniden üretir.

### Colab notu

- `output.optuna_work_dir: /content/optuna_work` — SQLite çalışma dosyası yerel diskte açılır; her denemeden sonra
  `output.optuna_dir`'e (Drive'da, ör. `/content/drive/MyDrive/<proje>/outputs/optuna`) atomik olarak yedeklenir.
  Oturum düşünce `/content` silinir; aynı komut çalışma dosyasını yedekten geri yükleyip devam eder. SQLite'ı doğrudan
  Drive üzerinde açmayın.
- `output.output_root` ve `output.results_root` da Drive'da olmalı (son eğitim checkpoint'leri ve `final_selection.json`
  oturum düşünce kaybolmasın).
- `output.save_last: false` önerilir: son eğitim aday düzeyinde devam eder (yarım aday baştan başlar), `last.pt`
  kullanılmaz; kapatmak Drive'a yazılan veriyi ve süreyi azaltır. `best.pt` (`save_best: true`) zorunludur.
- Üç modelin araması ve son eğitimi **aynı GPU tipinde** yapılır (bf16 sayısal davranışı, belirlenimci olmayan
  çekirdekler ve süre ölçümleri GPU'ya bağlıdır; karşılaştırma adil kalsın).
- **ConvNeXt V2-Tiny belleği**: batch 64, 224 px, bf16 ile eğitim adımının tepe belleği ~7,6 GB'tır (aşağıda
  "Modele özgü notlar" → Bellek). 8 GB'lık GPU'da pay ~0,6 GB'tır; 16 GB ve üzeri Colab GPU'larında bol pay kalır.
  GPU bf16 desteklemiyorsa çalışma hata verir (fp32'ye kendiliğinden geçilmez); batch boyutu hiçbir durumda
  kendiliğinden değiştirilmez.
- Colab'da önce `python scripts/check_setup.py` çalıştırın: bölüm 8 o GPU'daki tepe belleği ve lr 1e-3 kararlılığını
  raporlar (`outputs/setup_check.json` → `memory`).

### Yaklaşık maliyet

| Aşama | Epoch eşdeğeri |
|---|---|
| arama | ≈ 30 deneme × 15 epoch = 450 epoch (budanan denemeler erken biter; budama en erken yaklaşık `n_warmup_steps` + `patience` epoch sonra olur, bu yüzden gerçek sayı daha azdır) |
| son eğitim | 3 aday × 100 epoch = 300 epoch (+ her aday sonunda bir `best.pt` geri yükleme doğrulaması) |
| test | tek ileri geçiş (yalnızca seçilen aday) |

Süreyi tahmin etmek için epoch süresini (aşama 1'deki `train_log.csv` → `epoch_seconds`) bu sayılarla çarpın.
Arama sırasında her deneme satırı geçen süreyi yazar; `results/optuna/study_summary.json` → `total_trial_seconds`.

### Sonuçların okunması

- Arama ve son eğitim **aynı doğrulama setini** kullanır: aday seçimi de, `best.pt` epoch seçimi de doğrulama
  macro-F1'ine göredir. Bu yüzden doğrulama skorları iyimser yanlıdır; tarafsız tahmin yalnızca test skorudur.
- Test seti **yalnızca bir kez**, son eğitim bitip kazanan seçildikten sonra ve yalnızca kazanan için kullanılır.
  Test sonucuna bakılarak hiçbir ayar, aday veya checkpoint değiştirilmez.
- `12_son_egitim_top3.png`: 15 epoch'luk arama değeri ile 100 epoch'luk tam bütçe değeri arasındaki fark, kısa
  denemelerin sıralamayı ne kadar koruduğunu gösterir (sıra değişebilir; seçim tam bütçe değerine göredir).
- Modeller arası karşılaştırma `convnextv2_tiny_optuna.json` (ve diğer iki klasördeki karşılığı) üzerinden yapılır; dosyanın
  `arms.original` yapısı aşama 1'deki `*_no_optuna.json` ile aynıdır.

---

## Adım ayrıntıları

```powershell
python scripts/check_setup.py
```

Argüman almaz; her şey `config.yaml`'dan okunur. Sonuç `outputs/setup_check.json`; çıkış kodu `0` = bütün kontroller geçti.

| Adım | İçerik | Başarısızlıkta |
|---|---|---|
| config | yükle, doğrula (optuna bloğu dahil), `common_config_hash`, `search_settings_hash`, `outputs/resolved_config.yaml` | dur |
| ortam | timm ve optuna sürümü, kimlik `timm.list_models(pretrained=True)` içinde mi, cihaz, bf16 | dur (kural 4) |
| veri | etiket eşlemesi, bölüm × sınıf sayıları | sorun olarak işaretle |
| model | ağırlıklar, parametre sayısı, sınıflandırıcı (`head.fc`), eğitilebilirlik, **ağırlık aktarımı** (`verify_pretrained_transfer`), `drop_path_rate` kabulü, `pretrained_cfg` farkları | dur / sorun |
| ileri geçiş | eğitim batch'i, bf16 autocast, şekiller, sonluluk, tek geri yayılım | sorun olarak işaretle |
| sızıntı | pHash yakın kopya taraması (yalnızca rapor) | yalnızca rapor |
| arama | optuna sürümü, iki özet, arama uzayı tablosu, **ilk 3 başlangıç yapılandırması** (RandomSampler, bellekte, dosya yazmadan; tekrar üretilebilirlik), `drop_path_rate` uzayın iki ucunda (0.0 → etkin DropPath yok; 0.3 → 17/18 blok, en büyük `drop_prob` 0.3) model kurulumu, örneklenen `weight_decay`'in AdamW gruplarına ulaşması (decay grubunda örneklenen değer, no-decay grubunda — bias, LayerNorm, GRN gamma/beta — 0), `optuna_dir` (ve `optuna_work_dir`) yazılabilirliği | sorun olarak işaretle |
| bellek ve kararlılık (ConvNeXt'e özgü) | `drop_path_rate` ve `lr` üst sınırlarıyla (0.3, 1e-3) kurulan modelde gerçek eğitim batch'i (64 × 224 px), bf16 autocast: (a) tek ileri + geri geçişin tepe CUDA belleği; (b) `smoke.max_train_batches` (5) gerçek eğitim adımı (`engine.train_one_epoch`, AdamW, ısınmasız sabit lr 1e-3): kayıp sonlu mu, AdamW durumlarıyla tepe bellek | bellek yetmezse sorun (batch değiştirilmez); sonlu olmayan kayıp yalnızca rapor (aramada "unstable" budanır) |

### Arama

```powershell
python scripts/tune.py --step smoke
```

```powershell
python scripts/tune.py --step search
```

```powershell
python scripts/tune.py --step report
```

Komut satırı yalnızca adımı seçer. Test bölümü hiçbir adımda okunmaz (yalnızca `train` ve `val` taranır).

- **smoke**: `outputs/_smoke/optuna` altında ayrı bir study (her çalıştırmada sıfırdan). `smoke` bloğu kullanılır:
  `n_trials` (3) deneme, deneme başına `smoke.epochs` (2) epoch, epoch başına en çok 5 eğitim / 2 doğrulama batch'i.
  Denetimler: her deneme `trial.report` çağırdı mı; COMPLETE denemenin değeri bildirilen en iyi değere eşit mi;
  ilk denemede parametreler modele ve optimizer'a ulaştı mı (optimizer `initial_lr` ve `weight_decay` grupları,
  modeldeki en büyük DropPath `drop_prob`, eğitim kaybındaki `label_smoothing`); deneme klasörlerinde ağırlık
  dosyası yok mu; ilk deneme `startup_params(cfg)[0]` mı; depolama kapatılıp yeniden açılınca sayı korunuyor mu
  (2 deneme → kapat → aç → 1 deneme → toplam 3); `optuna_work_dir` ayarlıysa yedek güncel mi ve yedekten geri
  yükleme çalışıyor mu. Sonuç `outputs/_smoke/optuna_smoke_summary.json` (hash'ler ve ilk 3 başlangıç
  yapılandırmasıyla). Smoke'ta `override_train` yine `optuna.trial_epochs` ile çağrılır; yalnızca koşulan epoch
  sayısı (ve kosinüs çizelgesinin uzunluğu) `smoke.epochs`'tur.
- **search**: smoke geçmediyse veya `common_config_hash` / `search_settings_hash` smoke'takiyle aynı değilse
  başlamaz. Her deneme sonunda tek satırlık log: deneme no, durum, parametreler, değer, o ana kadarki en iyi,
  süre, sayılan/bütçe. Sonunda `--step report` çalışır.
- **report**: study'den `results/optuna/` raporu. Arama bitmemişse `study_summary.json` → `partial: true` ve
  grafik başlıklarında "KISMİ".

### Arama ayrıntıları (`src/search.py`)

- **objective**: parametreler → `override_train(cfg, **params, epochs=optuna.trial_epochs)` →
  `run_training(seed=optuna.trial_seed, epochs=trial_epochs, save_checkpoints=False, step_name="trial")`,
  `run_dir=<optuna_dir>/trials/trial_<NNN>/`. Epoch callback'i o ana kadarki en iyi doğrulama macro-F1'ini
  `trial.report(değer, step=epoch)` ile bildirir; `trial.should_prune()` ise `optuna.TrialPruned`. Dönüş değeri en
  iyi doğrulama macro-F1'idir. Denemede yalnızca `train_log.csv`, `run_summary.json`, `resolved_config.yaml`
  yazılır (budanan denemenin `run_summary.json`'unu objective yazar, `status: pruned`).
- **Deneme `user_attrs`**: `best_epoch`, `best_value`, `epochs_run`, `val_macro_f1_per_epoch`,
  `val_loss_per_epoch`, `train_loss_per_epoch`, `seconds`, `cuda_max_memory_allocated_gb`, `unstable`, `status`,
  `run_dir`.
- **Kararsızlık** (sonlu olmayan kayıp, `TrainingUnstable`): `unstable: true` ile işaretlenir ve `TrialPruned`
  ile kapatılır; bütçeden sayılır ve TPE bu bölgeyi kötü öğrenir. Hiçbir ayar değiştirilmez.
- **CUDA bellek yetmezliği**: deneme FAIL olur, arama durur, mesaj yazılır. Batch boyutu değiştirilmez. Aynı komut
  aramayı sürdürür; FAIL deneme aynı parametrelerle yeniden kuyruğa alınır.
- Her deneme sonunda DataLoader işçileri kapatılır ve GPU belleği boşaltılır (`run_training`'in `finally` bloğu
  + `gc_after_trial`).

### Depolama ve kaldığı yerden devam

- `optuna.storages.RDBStorage("sqlite:///<çalışma klasörü>/<study adı>.db", heartbeat_interval=60,
  grace_period=120, heartbeat_stale_trial_callback=RetryHeartbeatStaleTrialCallback(max_retry=3))`.
  Optuna 4.9'da `failed_trial_callback` / `RetryFailedTrialCallback` adları kullanımdan kaldırıldı (6.0'da
  silinecek); yerine geçen bu sınıf aynı davranışı ve aynı `system_attrs`'ı (`failed_trial`, `retry_history`) kullanır.
- `optuna_work_dir: null` → çalışma klasörü `optuna_dir`. Verilmişse çalışma dosyası `optuna_work_dir`'de tutulur;
  başlarken çalışma dosyası yoksa ve `optuna_dir`'de yedek varsa oradan geri yüklenir; her deneme bittikten sonra
  (`study.optimize` callback'i) `sqlite3` yedekleme API'siyle (`Connection.backup`) geçici bir dosyaya kopyalanır ve
  `optuna_dir`'deki yedeğin yerine atomik olarak (`os.replace`) konur. Colab'da çalışma dosyası `/content` altında,
  yedek Drive'da olur; SQLite doğrudan Drive üzerinde açılmaz (kilitlenme / bozulma riski).
- Study ilk oluşturulurken `user_attrs`: `model_key`, `timm_id`, `common_config_hash`, `search_settings_hash`,
  `versions` (optuna/timm/torch/python), `created_at`, `startup_params`; ardından başlangıç yapılandırmaları
  `enqueue_trial` ile kuyruğa alınır. Var olan study açılırken ilk dört değer config'le uyuşmuyorsa arama durur.
- Her başlangıçta `optuna.storages.fail_stale_trials(study)`: önceki oturumdan RUNNING kalan deneme FAIL olur ve
  aynı parametrelerle yeniden kuyruğa alınır. Kalp atışı 120 s dolmamış RUNNING deneme henüz bayat sayılmaz; kod
  dolana kadar bekler (en çok 240 s). Bu sürede bayatlamazsa aynı study'de başka bir süreç çalışıyor demektir ve
  arama durur. Yeniden kuyruğa alınmamış diğer FAIL denemeler (bellek yetmezliği, Ctrl+C) da aynı geri çağırmayla
  bir kez kuyruğa alınır (zincir başına en çok 3); böylece başlangıç yapılandırmaları kaybolmaz.
- Bütçe: `MaxTrialsCallback(n_trials, states=(COMPLETE, PRUNED))`; FAIL sayılmaz. Bütçe doluysa `study.optimize`
  hiç çağrılmaz.
- TPE tohumu = `sampler.seed + depolamadaki deneme sayısı` (süreç başlangıcında; WAITING dahil). Study ilk
  oluşturulduğunda 0'dır. Her oturumun tohumu `study.user_attrs["sampler_seeds"]` listesine eklenir.

> **Not:** Kesintisiz bir aramayla kesintiye uğramış bir aramanın TPE önerileri farklı olabilir (tohum her oturumda
> depolamadaki deneme sayısıyla kaydırılır ve TPE'nin iç durumu oturumlar arasında taşınmaz). İlk 10 deneme
> (`startup_params`, kuyrukta saklı) her durumda aynıdır.

### Arama raporu (`results/optuna/`)

| Dosya | İçerik |
|---|---|
| `trials.csv` | deneme başına bir satır: `number, state, unstable, value, last_reported_value, params_*, best_epoch, epochs_reported, seconds, cuda_max_memory_allocated_gb, retry_of_trial, datetime_start, datetime_complete, duration_s` |
| `study_summary.json` | `partial`, COMPLETE/PRUNED/FAIL/kararsız sayıları, en iyi deneme, değere göre ilk 3 COMPLETE (`top_complete`; eşitlikte küçük deneme no), başlangıç yapılandırmalarının hangi denemelerde koştuğu, `sampler_seeds`, toplam süre, ayarlar, hash'ler, sürümler, fANOVA önemleri |
| `08_optuna_gecmis.png` | x: deneme no, y: hedef. COMPLETE dolu nokta, PRUNED son bildirilen değerde içi boş gri nokta, kararsız kırmızı ×, o ana kadarki en iyi basamak çizgisi, ilk 3 halkalı |
| `09_optuna_ara_degerler.png` | her denemenin epoch başına bildirdiği değer; budananlar gri, ilk 3 renkli |
| `10_optuna_parametreler.png` | 2×2: her parametre (lr ve weight_decay log eksende) – hedef; durum ve ilk 3 işaretli |
| `11_optuna_onem.png` | `get_param_importances(..., FanovaImportanceEvaluator(seed=0))`, yatay çubuk; başlıkta "N COMPLETE denemeyle yaklaşık" |

Grafikler matplotlib ile, `src/report.py`'deki stil ve palet sabitleriyle çizilir. `trials.csv` pandas
gerektirmeden `csv` modülüyle yazılır (`study.trials_dataframe` pandas ister ve pandas `requirements.txt`'de
sabitlenmemiştir); sütun adları `trials_dataframe` ile uyumludur.

---

### Son eğitim (`scripts/tune.py --step final`)

- **Koşul**: arama bütçesi dolmuş (COMPLETE + PRUNED ≥ `n_trials`) ve study'nin kimliği (`common_config_hash`,
  `search_settings_hash`, model) config'le aynı; değilse başlamaz. `train.seeds` tek tohum olmalı; `output.save_best`
  true olmalı.
- **Adaylar**: değere göre ilk `final_top_k` (3) COMPLETE deneme; eşitlikte küçük deneme no. 3'ten az COMPLETE
  deneme varsa olanlarla devam edilir (uyarı); hiç yoksa durur.
- **Eğitim**: `override_train(cfg, **params)` (epochs = `train.epochs` = 100), `run_training(seed=train.seeds[0],
  step_name="final")`; erken durdurma kapalı, `best.pt` doğrulama macro-F1'e göre (`SELECTION_METRIC`), geri yükleme
  kontrolü açık. Klasör `outputs/fold0/original/final/rank<k>_trial<NNN>/`.
- **Her aday sonrası denetim** (biri tutmazsa adım durur): `early_stopped == false`, `epochs_run == train.epochs`,
  `best.pt` var, geri yükleme kontrolü yapıldı, `best_epoch` = `train_log.csv`'de en yüksek `val_macro_f1`'in ilk
  görüldüğü epoch.
- **Devam**: aday klasöründe `run_summary.json` varsa ve hash'ler + uygulanan parametreler (`train_overrides`) aynıysa
  aday atlanır. Yarım kalmış adayın dosyaları silinip baştan eğitilir.
- **Seçim**: tam bütçede en yüksek doğrulama macro-F1; eşitlikte daha yüksek arama değeri; o da eşitse küçük deneme
  no. Test setine bakılmaz.
- `outputs/fold0/final_selection.json`: her aday için `rank, trial, params, search_value` (15 epoch),
  `full_val_macro_f1`, `best_epoch, epochs_run, seconds, run_dir` (+ `restore_match, flags, resumed`); `selected`,
  `rule`, iki hash, `test_set_used: false`.
- `results/optuna/12_son_egitim_top3.png`: sol, adayların epoch başına doğrulama macro-F1 eğrileri (seçilen kalın,
  `best.pt` epoch'u işaretli); sağ, her aday için arama değeri (içi boş) → tam bütçe değeri (dolu).

### Test (`scripts/test.py`)

- **Koruma**: `outputs/fold0/final_selection.json` yoksa, tamamlanmamışsa ya da hash'ler config'le uyuşmuyorsa
  çalışmaz. Seçilen adayın `run_summary.json`'ındaki hash'ler ve uygulanan parametreler de denetlenir. Study
  (optuna bölümü için) test setinden önce salt okunur açılır.
- **Yalnızca seçilen adayın `best.pt`'si** test setinde bir kez değerlendirilir; diğer adaylar teste hiç sokulmaz
  (`results/test_report.json` → `evaluated_run_dirs`, `not_tested_candidates`).
- Aşama 1'deki çıktıların hepsi aynı şemayla: `results/runs.csv` (tek satır; `lr, weight_decay, label_smoothing,
  drop_path_rate` sütunlarında seçilen değerler), `results/<run_id>/` (metrics.json, per_class.csv,
  confusion_matrix.csv, predictions.csv), `results/summary.csv`, `results/test_metrics_summary.csv`,
  `results/figures/original/01–07` (`src/report.py` değişmeden).
- **`convnextv2_tiny_optuna.json`** (proje kökü): `report.build_run_record / build_arm_block / build_no_optuna_payload`
  yapısının aynısı, `report.write_no_optuna` ile yazılır. Farklar:
  `"schema": "kvasir_optuna_results/v1"`; `"stage": "optuna (TPE, 30 deneme × 15 epoch, en iyi 3 → 100 epoch)"`
  (config'den üretilir); `hyperparameters` = seçilen değerlerle çözümlenmiş tam train bloğu (+ input, augment, aşama 1
  ile aynı biçim); `common_config_hash`'ten sonra `search_settings_hash`; `arms`'tan önce `optuna` bölümü:
  `study_name, settings` (optuna bloğu), `versions, counts {complete, pruned, fail, unstable}, search_seconds,
  final_seconds, best_trial {number, value, params}, top_k [{rank, trial, params, search_value, full_val_macro_f1,
  best_epoch}], selected {trial, params, rule}, trials [{number, state, value, params, best_epoch, seconds,
  intermediate}]` (bütün denemeler; `intermediate` epoch sırasıyla bildirilen değerler). Payload'ı kuran kod
  `src/optuna_report.py`'dedir; `src/report.py` aşama 1 ile byte düzeyinde aynıdır.

---

## config.yaml referansı

`model`, `data`, `input`, `augment` ve `train` blokları aşama 1'deki değerleriyle aynıdır (`train.epochs: 100`,
`seeds: [0]`, `early_stopping: {metric: val_macro_f1, patience: 0}`, artırma kapalı). `train` bloğundaki `lr`,
`weight_decay`, `label_smoothing` ve `drop_path_rate` **referans** değerlerdir: aramada ve son eğitimde yerlerine
aranan değerler geçer (`src.config.override_train`).

**optuna** (üç model klasöründe birebir aynı, yorumlar dahil):

```yaml
optuna:
  objective: val_macro_f1_best      # deneme içindeki en iyi epoch'un doğrulama macro-F1'i
  direction: maximize
  n_trials: 30                      # COMPLETE + PRUNED sayılır; FAIL sayılmaz, yeniden denenir
  trial_epochs: 15                  # deneme başına epoch; kosinüs 15 epoch'a göre, ısınma train.warmup_epochs
  trial_seed: 0                     # her denemede aynı tohum
  sampler: {name: tpe, seed: 0, multivariate: true, n_startup_trials: 10}
  pruner: {name: patient_median, n_startup_trials: 5, n_warmup_steps: 3, patience: 2}
  search_space:                     # suggest sırası kodda sabit: lr, weight_decay, label_smoothing, drop_path_rate
    lr:              {low: 1.0e-5, high: 1.0e-3, log: true}
    weight_decay:    {low: 1.0e-6, high: 1.0e-1, log: true}
    label_smoothing: {low: 0.0,    high: 0.2,    log: false}
    drop_path_rate:  {low: 0.0,    high: 0.3,    log: false}
  final_top_k: 3                    # en iyi 3 COMPLETE deneme train.epochs (100) ile yeniden eğitilir
```

Doğrulayıcı kuralları (bütün hatalar tek `ConfigError`'da listelenir; tanınmayan anahtar, tür ve aralık denetlenir):

- `search_space` anahtarları yalnızca `lr, weight_decay, label_smoothing, drop_path_rate` (dördü de zorunlu);
  `low < high`; `log: true` ise `low > 0`; sınırlar `train` bloğundaki tanım aralığında (`lr > 0`,
  `weight_decay ≥ 0`, `0 ≤ label_smoothing < 1`, `0 ≤ drop_path_rate < 1`).
- `n_trials ≥ 1`; `1 ≤ trial_epochs ≤ train.epochs`; `train.warmup_epochs < trial_epochs`.
- `sampler.name ∈ {tpe}`; `pruner.name ∈ {patient_median}`; `1 ≤ sampler.n_startup_trials ≤ n_trials`;
  `1 ≤ final_top_k ≤ n_trials`; `objective ∈ {val_macro_f1_best}`; `direction ∈ {maximize}`.
- `train.early_stopping.patience` **0** ve `train.early_stopping.metric` **val_macro_f1** olmalı (aşama 1 kararı:
  erken durdurma kapalı, seçim metriği doğrulama macro-F1). Farklıysa `ConfigError`.

**smoke**: `{epochs: 2, max_train_batches: 5, max_val_batches: 2, n_trials: 3}` — Optuna smoke testi (Prompt 2).

**output**: `output_root`, `results_root`, `save_best`, `save_last`, `optuna_dir: outputs/optuna`,
`optuna_work_dir: null`. `null` ise çalışma dosyası doğrudan `optuna_dir`'de tutulur; Colab'da `/content` altında
bir yol verilir ve her denemeden sonra `optuna_dir`'e yedeklenir (Prompt 2).

### `override_train`

```python
from src.config import load_config, override_train
cfg = load_config()
cfg_t = override_train(cfg, lr=3.0e-4, weight_decay=1.0e-3, label_smoothing=0.1, drop_path_rate=0.1, epochs=15)
```

`dataclasses.replace` ile yeni bir `Config` döndürür (verilen değişmez). Değiştirilebilen alanlar: `lr`,
`weight_decay`, `label_smoothing`, `drop_path_rate`, `epochs`. Bilinmeyen anahtar, yanlış tür veya tanım aralığı
dışı değer → `ConfigError`. `common_config_hash` ve `search_settings_hash` değişmez; uygulanan değerler
`resolved_config.yaml` ve `run_summary.json` içinde `train_overrides` olarak görünür.

### `run_training` (src/engine.py) — aşama 2 eklentileri

- `epoch_callback(epoch, val_metrics)`: her epoch'un doğrulamasından, log satırından ve checkpoint kaydından sonra
  çağrılır. İçinden fırlatılan istisna (ör. `optuna.TrialPruned`) yukarı iletilir; önce `try/finally` ile
  DataLoader işçileri kapatılır, model/optimizer başvuruları bırakılır ve CUDA önbelleği boşaltılır.
- `save_checkpoints`: `False` → `best.pt`/`last.pt` yazılmaz, geri yükleme kontrolü atlanır (arama denemeleri);
  `True` → ikisi de yazılır; `None` (varsayılan) → `output.save_best`/`output.save_last`.
- Varsayılan argümanlarla davranış aşama 1 ile aynıdır. `run_summary.json` ek olarak AdamW parametre grubu
  sayılarını (`param_groups: {weight_decay, no_weight_decay}`), `train_overrides` ve `search_settings_hash` içerir.

---

## Özetler

### common_config_hash

`input`, `augment`, `train` **ve `optuna`** bloklarının YAML'dan okunan ham değerleri kanonik JSON'a çevrilir
(anahtarlar sıralı, boşluksuz) ve SHA-256 ile özetlenir. Aşama 2'de ortak özet arama ayarlarını da kapsar; üç
klasörde bu dört blok birebir aynıysa özet aynıdır:

```
08eac5e40ecd3705d3117df87d0fa94562393afb186151a641d8cc407e6eb5f4
```

(Aşama 1'deki üç bloklu özet `441e647f…` idi; blok kümesi değiştiği için değer değişti.)

### search_settings_hash

Yalnızca `optuna` bloğunun kanonik JSON'unun (sort_keys, boşluksuz) SHA-256'sı:

```
59a58865771f6d8f999a33efd280744cb2627de4c04e51a233cc8c14514a952c
```

İki özet `check_setup.py` çıktısında, `outputs/setup_check.json`'da ve her `resolved_config.yaml`'da yazılıdır;
diğer iki klasördeki değerlerle karşılaştırın.

---

## Modele özgü notlar (`convnextv2_tiny.fcmae_ft_in22k_in1k`, timm 1.0.31)

- Mimari: timm `ConvNeXt` sınıfı (V2: GRN'li bloklar), derinlikler 3-3-9-3 = 18 blok, kanal 96-192-384-768.
  Ağırlık kartı: FCMAE ön eğitimi → ImageNet-22k → ImageNet-1k ince ayarı, 224 px.
- Parametre: **27.872.648** (8 sınıflı başlıkla), hepsi eğitilebilir (`finetune: full`).
- Sınıflandırıcı katman: **`head.fc`** → `Linear(768, 8)`. Ağırlık yüklenirken `head.fc.weight/bias` eksik
  bildirilir; bu beklenen durumdur (başlık yeniden kurulur). `head.norm` (LayerNorm) gövdeye aittir ve pretrained gelir.
- **Ağırlık aktarımı** (`verify_pretrained_transfer`): aynı kimlik ağırlık kartı sınıf sayısıyla (1000) ikinci kez
  kurulur ve `head.fc` dışındaki bütün tensörler bit düzeyinde karşılaştırılır. Bu makinede: gövdenin **198 tensörü
  bit düzeyinde aynı**; başlık şekli `[8, 768]` ↔ `[1000, 768]`, ağırlık std ≈ 0,0197 (trunc_normal 0,02), bias sıfır
  → başlık **yeniden kurulmuş**.
- **AdamW no-decay grubu** (`wd_exclude_bias_norm: true`): bias ve 1-boyutlu parametreler (LayerNorm ağırlık/bias,
  GRN gamma/beta) weight decay 0 alır. AdamW grupları: weight decay'li 59 tensör (27.762.144 parametre), weight
  decay 0 olan 141 tensör (110.504 parametre; bias, 38 norm tensörü, 36 GRN tensörü). `check_setup.py` örneklenen
  `weight_decay`'in (ilk başlangıç yapılandırması, 0.00376658) `override_train` → `engine.build_optimizer` yoluyla
  decay grubuna ulaştığını, no-decay grubunun 0 kaldığını ve grubun tam olarak bias + 1-boyutlu parametreler
  olduğunu doğrular.
- **DropPath**: ConvNeXt bloklarında; oran bloklar boyunca 0 → `drop_path_rate` doğrusal artar (ilk blok 0 alır ve
  `Identity` olur). 18 bloğun **17'sinde** DropPath etkindir; en büyük `drop_prob` son bloğunkidir. timm oranları
  `torch.linspace` (float32) ile ürettiği için 0.3 → 0.30000001192…; `check_setup.py` bu karşılaştırmayı float32
  toleransıyla (`rel_tol=1e-6`) yapar. Arama uzayının iki ucunda model kurulur ve doğrulanır: `drop_path_rate = 0.0`
  → hiç DropPath modülü yok (bütün bloklarda `Identity`); `0.3` → 17/18 blokta etkin, en büyük `drop_prob` 0.3.
- `create_kwargs` boş kalır.
- **pretrained_cfg ile config farkları** (yalnızca rapor, değiştirilmez):
  - `test_input_size` 3×288×288 öneriliyor → girdi **224 px** kalır (proje kararı).
  - `crop_pct` 0.875 (merkez kırpma) → bizde kırpma yok (`squash`, etkin crop_pct 1.0).
  - `input_size` 224, `mean/std` ImageNet, `interpolation` bicubic, `test_crop_pct` 1.0 → config ile **aynı**.
- **Bellek (bu makinede, RTX 4060 Laptop, 8,59 GB = 8 GiB):** aşama 1'de batch 64 × 224 px, bf16 autocast ile tek
  eğitim adımı (ileri + geri) için CUDA tepe belleği **7,48 GB**, AdamW durumlarıyla eğitimde (smoke) **7,60 GB**
  ölçülmüştü. Aşama 2'de `check_setup.py` (bölüm 8) ölçümü arama uzayının en kötü durumunda
  (`drop_path_rate = 0.3`, `lr = 1e-3`) yapar (`outputs/setup_check.json` → `memory`):

  | Ölçüm (batch 64, 224 px, bf16, drop_path 0.3) | tepe ayrılan | tepe rezerve | pay (GPU − rezerve) |
  |---|---|---|---|
  | tek ileri + geri geçiş (optimizer adımı yok) | **7,37 GB** | 7,93 GB | 0,66 GB |
  | 5 eğitim adımı, AdamW durumlarıyla (aramadaki gerçek adım) | **7,60 GB** | 7,94 GB | 0,64 GB |

  Pay dardır; başka bir GPU işlemi (tarayıcı, ikinci eğitim) aynı anda çalışırsa bellek yetmezliği beklenir. Batch
  boyutu **kendiliğinden değiştirilmez** (ortak blok, üç klasörde aynı olmalı); karar kullanıcıya aittir. Aramada
  bellek yetmezliği olursa deneme FAIL olur ve arama net bir mesajla durur (aşağıda "Arama hattının doğrulanması").
- **lr = 1e-3 kararlılığı**: arama üst sınırında, ısınmasız sabit lr 1e-3 ile 5 gerçek eğitim adımında kayıp sonlu
  kaldı (2,11 → 2,25 → 2,90 → 1,89 → 2,33; dalgalı ama sonlu). Aramada sonlu olmayan kayıp olursa deneme
  "unstable" olarak budanır (hiçbir ayar değiştirilmez).
- `src/model.py` aşama 1 `ConvNeXt/src/model.py` ile byte düzeyinde aynıdır. Paylaşılan kodun beklediği arayüz
  (`build_model(cfg, num_classes, pretrained=None)`, `param_groups_for_weight_decay(model, weight_decay,
  exclude_bias_norm)`, `ModelError`) ve `check_setup.py`'nin kullandığı fonksiyonların imzaları (`verify_pretrained_transfer`,
  `check_drop_path_accepted`, `classifier_name`, `pretrained_cfg_diff`) referans `model.py` ile aynıdır; uyarlama
  gerekmedi. Referanstaki `drop_path_stats` ConvNeXt `model.py`'de yoktur; `check_setup.py` kendi yardımcısını
  (ConvNeXt `stages[*].blocks` sayımıyla) kullanır.
- **Windows notu (süre)**: bu makinede her denemenin ilk epoch'unda ~1,5–2 dk sabit gecikme görüldü (smoke'ta
  5 batch'lik ilk epoch ~115 s, ikinci epoch ~10–20 s). ResNet-18 referansında da aynıdır, yani modelden bağımsızdır;
  büyük olasılıkla DataLoader işçilerinin (`num_workers: 8`) Windows'ta spawn ile başlatılmasından kaynaklanır
  (ölçülmedi). Colab (Linux, fork) süreleri farklı olacaktır.

### Arama hattının bu modelde doğrulanması (Prompt 2/3, 2026-12-08, RTX 4060 Laptop)

Bütün denemeler geçici config kopyalarıyla yapıldı; teslim edilen `config.yaml` (yer tutucu yollar, `n_trials: 30`,
`trial_epochs: 15`, `train.epochs: 100`, `final_top_k: 3`) değişmedi. Paylaşılan 12 dosyada değişiklik gerekmedi.

| Kontrol | Kurulum | Sonuç |
|---|---|---|
| `tune.py --step smoke` | gerçek bölme, `smoke` bloğu (3 deneme × 2 epoch, en çok 5/2 batch) | GEÇTİ (8/8 denetim). Özet alanları referansın smoke özetiyle aynı; ilk 3 başlangıç yapılandırması ve hash'ler referansla aynı. Parametreler modele ulaştı: optimizer `initial_lr` = örneklenen lr, weight decay grupları [0.00377, 0], en büyük `drop_prob` 0.1635 (17 DropPath), eğitim kaybında `label_smoothing` 0.1206 |
| `check_setup.py` (bölüm 7–8) | gerçek bölme | GEÇTİ: `drop_path_rate` 0.0 → 0/18, 0.3 → 17/18 ve en büyük `drop_prob` 0.3; weight_decay grupları [örneklenen, 0]; lr 1e-3 ile 5 adım sonlu; tepe bellek tablosu yukarıda |
| kararsızlık yolu | eğitim kaybı NaN'a zorlandı (test sürecinde yama), lr = 1e-3 | deneme **PRUNED**, `user_attrs.unstable = true`, `status = unstable`, `run_summary.json` → `unstable`; ayarlar değişmedi |
| bellek yetmezliği yolu | `run_training` `torch.cuda.OutOfMemoryError` fırlatacak şekilde yamalandı, `tune.step_search` çağrıldı | dönüş kodu 1, "CUDA bellek yetmezliği … Batch boyutu, çözünürlük veya öğrenme oranı kendiliğinden değiştirilmedi" mesajı, deneme FAIL (`status = oom`), config değişmedi (batch 64, 224 px, lr 1e-4); yeniden başlatma adımı (`requeue_unretried_failures`) aynı parametrelerle kuyruğa aldı |
| arama + kesinti/devam | küçük fixture (gerçek bölmeden kopya: train 150/sınıf, val 40/sınıf); `n_trials 4`, `trial_epochs 2`, `warmup_epochs 1`, `sampler.n_startup_trials 2`, pruner 1/0/0 (doğrulayıcı `n_startup_trials ≤ n_trials` ve `warmup < trial_epochs` ister) | 2. deneme (#1) epoch 1 bittiğinde süreç ağacı zorla öldürüldü; aynı komutla yeniden başlatınca #1 bayat sayılıp FAIL yapıldı ve aynı parametrelerle #2 olarak koşuldu (epoch 1 metrikleri birebir aynı: train 1.9300, val mF1 0.6791). Sayılan deneme **4/4'te durdu** (COMPLETE 4, FAIL 1); üçüncü çalıştırmada "Bütçe dolu (4/4); optimize çağrılmıyor". TPE tohumları 0 → 2 → 5. Deneme klasörlerinde ağırlık dosyası yok. Denemelerde tepe bellek 7,60 GB |
| `--step report` | aynı study | `trials.csv` (#2 `retry_of_trial = 1`), `study_summary.json` (`partial: false`), 08–11 grafikleri açılıp kontrol edildi: FAIL denemesinin noktası yok, ilk 3 halkalı, en iyi basamak çizgisi doğru, fANOVA "4 COMPLETE denemeyle yaklaşık" |

---

### Son eğitim ve test doğrulaması (Prompt 3/3, 2026-12-08, RTX 4060 Laptop)

Geçici kopyada uçtan uca koşuldu; teslim edilen `config.yaml` değişmedi. Kopyadaki farklar: train/val için gerçek
bölmeden küçük bir fixture (train 150/sınıf, val 40/sınıf), test için gerçek test bölümü (1200 görüntü);
`n_trials 4`, `trial_epochs 2`, `warmup_epochs 1`, `sampler.n_startup_trials 2`, pruner 1/0/0, `final_top_k 2`,
`train.epochs 3`; `model.pretrained: true` kaldı. Referans (`Resnet-18 Optuna`) aynı kopya ayarlarıyla ayrıca
koşuldu; iki kopyada `common_config_hash` ve `search_settings_hash` aynıdır.

```powershell
python scripts/tune.py --step smoke
```

```powershell
python scripts/tune.py --step search
```

```powershell
python scripts/tune.py --step final
```

```powershell
python scripts/test.py
```

| Kontrol | Sonuç |
|---|---|
| smoke | GEÇTİ |
| search (4 × 2 epoch) | 3. denemede (#2) süreç Windows'ta native bir CUDA hatasıyla durdu (`c10_cuda_check` → `CUDAEvent::record`, pinned bellek ayırıcısında; sürücü/TDR olayı yok, yeniden üretilmedi). Aynı komut kaldığı yerden sürdürdü: #2 FAIL yapıldı ve aynı parametrelerle #3 olarak koşuldu (epoch 1 metrikleri birebir aynı); sayım 4/4'te durdu |
| final reddi | arama bitmeden `--step final` "Arama bitmedi (2/4 deneme sayıldı); son eğitim başlamaz" ile, `test.py` "Test reddedildi: … final_selection.json yok" ile durdu |
| final kesinti/devam | 2. aday epoch 1'i bitirdiğinde süreç ağacı zorla öldürüldü. Yeniden başlatınca 1. aday (#3) "zaten bitmiş … atlanıyor", 2. aday (#4) baştan eğitildi (epoch 1 metrikleri birebir aynı). Seçilen: #3 (tam bütçe val mF1 0.8959 > 0.8600) |
| aday denetimi (koddan bağımsız betik) | her iki adayda `early_stopped: false`, `epochs_run = 3 = train.epochs` (train_log.csv 3 satır), `best_epoch` = train_log.csv'de en yüksek `val_macro_f1`'in ilk görüldüğü epoch (ikisinde de 3), `best.pt` var. Referansta da aynı (best_epoch 2 ve 3) |
| test kapsamı | `test_report.json` → `evaluated_run_dirs` yalnızca seçilen aday, `not_tested_candidates` = 2. aday; `results/` altında tek run klasörü (`convnextv2_tiny_fold0_original_seed0`). Test yolu smoke/search/final günlüklerinin hiçbirinde geçmiyor. Test: mF1 0.9114, acc 0.9117, AUC 0.9941 (3 epoch'luk kısa koşu; anlamı yok, yalnızca hat doğrulaması) |
| `convnextv2_tiny_optuna.json` ↔ `resnet18_optuna.json` | anahtar ağacı aynı: iki dosyada da 352 yol, yalnız birinde olan yol yok, yapısal tür farkı yok, üst düzey anahtar sırası aynı (listelerde eleman sayısı değer sayıldı) |
| grafikler | `results/figures/original/01–07` ve `results/optuna/08–12` açılıp kontrol edildi; uzun sınıf adlarında (`dyed-resection-margins`, `ulcerative-colitis`) etiket çakışması yok. Kozmetik: 07'de 3 epoch'luk koşuda ara tick'ler kesirli (100 epoch'ta sorun değil); 08/09 lejantında budanan deneme olmasa da "PRUNED" girdisi var; 11'de sağda boş alan |

Not: fixture klasörü test sırasında geçici klasör temizliğiyle silindi; aynı deterministik seçimle (sınıf başına sıralı
ilk N dosya) yeniden oluşturulup `test.py` çalıştırıldı (test yalnızca gerçek test bölümünü okur).

---

## Varsayımlar (aşama 2'ye özgü)

1. `search_space`'in dört anahtarı da zorunludur; tanım aralıkları `train` bloğundaki doğrulamayla aynıdır.
2. `final_top_k ≤ n_trials` ve `optuna_work_dir` `optuna_dir` ile aynı klasörü gösteremez (aynıysa `null` yazılır).
3. `check_setup.py`'deki başlangıç yapılandırmaları raporu `src/search.py`'deki aynı suggest fonksiyonunu kullanır;
   geçici study'deki denemeler `FAIL` olarak kapatılır (yalnızca üretim; değer yok) ve hiçbir dosya yazılmaz.
4. `epoch_callback` checkpoint kaydından **sonra** çağrılır: böylece son eğitimde callback (ör. yedekleme) o epoch'un
   `best.pt`/`last.pt` dosyalarını görür. Arama denemelerinde checkpoint yazılmaz. Callback'e verilen sözlük
   doğrulama metriklerine ek olarak o epoch'un `train_loss` ve `lr` değerlerini taşır.
5. Budanan bir denemenin hedef değeri olarak (grafik ve rapor) **son bildirilen değer**, yani o ana kadarki en iyi
   doğrulama macro-F1'i kullanılır. Optuna PRUNED denemeye değer atamaz.
6. Arama tek kolda yapılır (`data.arms: [original]`); birden fazla kol verilirse arama başlamaz.

Aşama 1 varsayımları (veri düzeni, resize, determinizm, çizelge, best.pt kuralı vb.) aynen geçerlidir; ayrıntılar
aşama 1 `ConvNeXt/README.md` → "Varsayımlar".

---

## Sorun giderme

- **Süreç Python hata iletisi olmadan, `Unhandled exception caught in c10/util/AbortHandler.h` ile bitti** → bu makinede
  bir kez görüldü (native CUDA hatası). Ayar değiştirmeden aynı komutu yeniden çalıştırın: yarım deneme kalp atışı
  süresi dolunca FAIL yapılır ve aynı parametrelerle yeniden koşulur; son eğitimde bitmiş adaylar atlanır.

- **`yer tutucu doldurulmamış: '<TRAIN_PATH>'`** → `config.yaml` içindeki `train_path / val_path / test_path`
  yollarını yazın (Colab'da `kvasir_split/{train,val,test}`).
- **`train.early_stopping.patience: aşama 2'de 0 olmalı`** → erken durdurma aşama 2'de kapalıdır; denemelerde yalnızca budama var.
- **`optuna.search_space...: tanınmayan anahtar`** → arama uzayı yalnızca dört parametredir; üç klasörde aynı kalmalıdır.
- **`output.optuna_dir yazılabilir değil`** → klasör izinlerini veya Colab'da Drive bağlantısını kontrol edin.
- **`No module named 'optuna'`** → `pip install -r requirements.txt`.
- **`smoke geçmeden arama başlamaz`** / **`config.yaml son smoke'tan beri değişti`** →
  `python scripts/tune.py --step smoke`, sonra `--step search`.
- **`Study ... farklı ayarlarla oluşturulmuş`** → `optuna_dir`'deki eski `.db` dosyası başka bir config'le üretilmiş;
  bilinçli olarak taşıyın.
- **`RUNNING deneme(ler) ... bayatlamadı`** → aynı study'de başka bir süreç çalışıyor (ör. Colab'da iki hücre);
  onu durdurun.
- **Yeniden başlatınca "bekleniyor..."** → önceki oturumun yarım denemesi 120 s kalp atışı süresi dolunca FAIL
  sayılır ve aynı parametrelerle yeniden kuyruğa alınır; bu beklenen davranıştır.
- **`CUDA bellek yetmezliği`** → arama (veya son eğitim) durdu; ayar değiştirilmedi. Karar sizin; aynı komut kaldığı
  yerden sürdürür. ConvNeXt V2-Tiny'de 8 GB GPU'da pay dardır ("Modele özgü notlar" → Bellek); başka bir GPU işlemi
  (tarayıcı, ikinci eğitim) açıksa kapatın. Batch boyutu değişikliği üç klasörde aynı yapılması gereken açık bir karardır.
- **`Arama bitmedi (n/30 deneme sayıldı); son eğitim başlamaz`** → `python scripts/tune.py --step search`.
- **`Aday #N ...: early_stopped / epochs_run / best_epoch ...`** → son eğitim denetimi tutmadı; config'i ve
  `train_log.csv`'yi kontrol edin. Hiçbir şey kendiliğinden düzeltilmez.
- **`Test reddedildi: .../final_selection.json yok`** → önce `python scripts/tune.py --step final`.
- **`final_selection.json farklı bir ..._hash ile üretilmiş`** → config son eğitimden sonra değişmiş; test yapılmaz.

---

## Paylaşılan dosyaların MD5 özetleri

Bu 12 dosya üç Optuna klasöründe (`Resnet-18 Optuna`, `ConvNeXt Optuna`, `DeiT III Small Optuna`) byte düzeyinde
aynı olmalıdır. Bu klasördeki değerler referans (`Resnet-18 Optuna`) ile karşılaştırıldı ve aynıdır (komut:
[Paylaşılan ve modele özgü dosyalar](#paylaşılan-ve-modele-özgü-dosyalar); `Get-FileHash` büyük harf yazar).
`src/report.py` ayrıca aşama 1 klasörlerindekiyle de aynıdır.

| Dosya | MD5 |
|---|---|
| `src/config.py` | `3D2F0A52FCDCF39B49A303C3530B814E` |
| `src/data.py` | `5C2B3FA655B584B45C5CBFE337BF14B8` |
| `src/engine.py` | `65A543F91C7E904DBCC02B628861BCDF` |
| `src/metrics.py` | `98D6936553157A12D3835E470B1FD0FA` |
| `src/evaluate.py` | `DF859D38BDF5C2FDDFD0C335E44F96B8` |
| `src/report.py` | `C9C0A34B418417D74F4B80E562CA0DDC` |
| `src/utils.py` | `E8A9894DC12109A7CC8E8096B1E77307` |
| `src/search.py` | `EB2E019D3DCA09F770C80EE0EEAF605C` |
| `src/optuna_report.py` | `4D41F5C0C8ED3BF9FC8F4951AC364EE7` |
| `scripts/tune.py` | `EBC94D62715E087CA671A3EA832BD1AA` |
| `scripts/test.py` | `30024ECF85F3BB420EBBEA7530D33FC1` |
| `requirements.txt` | `5EB4D8FC5B65911B143AB5C192E7A3C6` |
