# Endoskopik Görüntülerde Parlama Gidermenin Sınıflandırma Başarımına Etkisi (Kvasir v2)

[![CI](https://github.com/EmircanOzkaya17/kvasir-specular-reflection-study/actions/workflows/ci.yml/badge.svg)](https://github.com/EmircanOzkaya17/kvasir-specular-reflection-study/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](requirements.txt)
[![Weights: v1.0.0](https://img.shields.io/badge/weights-v1.0.0-informational.svg)](https://github.com/EmircanOzkaya17/kvasir-specular-reflection-study/releases/tag/v1.0.0)

Endoskopide ışık kaynağı ıslak mukoza üzerinde ayna yansımaları (**parlama**, *specular reflection*) oluşturur.
Bu depo, küçük ölçekli parlamaların klasik görüntü işlemeyle giderilmesinin derin öğrenme tabanlı
sınıflandırma başarımını değiştirip değiştirmediğini **kontrollü bir deneyle** inceler: 3 mimari ×
2 veri kolu (işlenmemiş / parlaması giderilmiş) × 2 hiperparametre stratejisi (sabit / Optuna) = **12 eğitim**.

> **Kısaca sonuç.** Parlama giderme, iyi ayarlanmış modellerde sınıflandırma başarımını anlamlı biçimde
> değiştirmedi: Optuna ile ayarlanmış üç modelde fark −0,3 ile +0,7 yüzde puan arasında kaldı ve %95 güven
> aralıklarının hepsi sıfırı kapsıyor. Tek anlamlı fark, **sabit hiperparametreli ResNet-18**'de görüldü
> (+2,4 puan, Holm p = 0,009). Ancak bu fark doğrulama setinde tekrar etmiyor, en az parlamalı görüntülerde
> yoğunlaşıyor ve hiperparametre araması yapılınca kayboluyor. Bu yüzden parlamanın kendisinden çok tek tohumlu
> eğitimin oynaklığına işaret ediyor. Hataların %69'u, parlamayla ilgisi olmayan iki görsel sınırda
> toplanıyor: özofajit ↔ normal z-çizgisi ve iki boyalı polip sınıfı.

![Parlama giderme örneği: solda özgün görüntü, sağda parlaması giderilmiş görüntü](preprocessing/ornek_ciktilar/polyps/01_8f9e1321.jpg)

---

## İçindekiler

1. [Araştırma soruları](#1-araştırma-soruları)
2. [Deney tasarımı](#2-deney-tasarımı)
3. [Sonuçlar](#3-sonuçlar)
4. [Sonuçların değerlendirilmesi](#4-sonuçların-değerlendirilmesi)
5. [Kısıtlar](#5-kısıtlar)
6. [Depo yapısı](#6-depo-yapısı)
7. [Kurulum ve yeniden üretim](#7-kurulum-ve-yeniden-üretim)
8. [Eğitilmiş ağırlıklar](#8-eğitilmiş-ağırlıklar)
9. [Ortam](#9-ortam)
10. [Atıf](#10-atıf)
11. [Lisans](#11-lisans)

---

## 1. Araştırma soruları

1. **Veri etkisi:** Aynı model ve aynı hiperparametrelerle eğitildiğinde, parlaması giderilmiş veri işlenmemiş
   veriye göre farklı bir başarım sağlıyor mu?
2. **Arama etkisi:** Kısıtlı bir bütçeyle yapılan Optuna hiperparametre araması, sabit hiperparametrelere göre
   başarımı nasıl değiştiriyor?
3. **Mimari farkı:** Bu etkiler klasik CNN (ResNet-18), modern CNN (ConvNeXt V2) ve görüntü transformer'ı
   (DeiT III) arasında farklılık gösteriyor mu?

Çalışmanın amacı en iyi parlama giderme yöntemini geliştirmek **değil**, tanımlı ve sabit bir ön işleme
müdahalesinin etkisini ölçmektir. Yöntem ve gerekçelerin ayrıntısı: [`docs/makale_hazirlik_raporu.html`](docs/makale_hazirlik_raporu.html).

## 2. Deney tasarımı

### 2.1 Veri seti ve bölme

- **Kvasir v2:** 8 sınıf × 1.000 = 8.000 endoskopi görüntüsü (anatomik işaretler: `normal-z-line`,
  `normal-pylorus`, `normal-cecum` · bulgular: `esophagitis`, `polyps`, `ulcerative-colitis` · polip çıkarma:
  `dyed-lifted-polyps`, `dyed-resection-margins`).
- **Bölme:** %70 / %15 / %15, katmanlı, tohum 0 → train 5.599 · val 1.201 · test 1.200 (sınıf başına 150).
- **Sızıntı önlemi:** pHash ile bulunan 40 yakın kopya grubu (81 görüntü) bütün olarak tek bölüme atandı.
- İki veri kolu **aynı bölmeyi** kullanır; aralarındaki tek fark ön işlemedir. Ayrıntılar: [`data/README.md`](data/README.md).

### 2.2 Parlama giderme

Kod: [`preprocessing/parlama_giderme.py`](preprocessing/parlama_giderme.py). Deterministik, etiket kullanmayan,
klasik bir yöntem:

1. **Tespit:** HSV eşikleme (çok parlak + renksiz, çevresine göre belirgin parlak veya doymuş beyaz pikseller).
   Görüntü alanının yaklaşık %0,6'sından küçük bölgeler parlama kabul edilir, parlamanın çevresindeki koyu hale de
   maskeye eklenir.
2. **Koruma:** Ekran yazıları ve endoskop konum kutusu (üç ekran düzeni için ayrı bölgeler) ile siyah çerçeve
   onarıma dahil edilmez.
3. **Doldurma:** Yalnızca sağlıklı piksellerden, çok ölçekli normalize konvolüsyon ve kenarda yumuşak geçiş.
4. Bütün piksel parametreleri 720×576 referansına göre çözünürlükle ölçeklenir. Çıktı kayıpsız PNG'dir.

Test setinde onarılan alan görüntü başına ortalama %3,5'tir (sınıf ortalamaları %2,2–4,9). Geniş, aşırı pozlanmış
alanlara bilerek dokunulmaz. Her sınıftan örnekler: [`preprocessing/ornek_ciktilar/`](preprocessing/ornek_ciktilar/).

### 2.3 Modeller

| Mimari ailesi | Model (`timm` kimliği) | Parametre | Rol |
|---|---|---|---|
| Klasik CNN | `resnet18.a1_in1k` | 11,2 M | Taban çizgisi |
| Modern CNN | `convnextv2_tiny.fcmae_ft_in22k_in1k` | 27,9 M | Modern eğitim tarifli evrişimli ağ |
| Görüntü transformer'ı | `deit3_small_patch16_224.fb_in22k_ft_in1k` | 21,7 M | Yama tabanlı, yerel örtmelere daha dayanıklı olması beklenen ağ |

### 2.4 Ortak eğitim tarifi (bütün koşullarda aynı)

224×224 kırpmasız yeniden boyutlandırma (bicubic) · ImageNet normalizasyonu · **veri artırma yok** · batch 64 ·
AdamW (bias/normalizasyon parametrelerine weight decay yok) · 3 epoch doğrusal ısınma + kosinüs · gradyan
kırpma 1.0 · tam ince ayar · **100 epoch, erken durdurma yok** · `best.pt` = doğrulama macro-F1'i en yüksek
epoch · tohum 0 · deterministik cuDNN. Ortak ayarların SHA-256 özeti (`common_config_hash`) her çalışmaya yazılır.

**Sabit hiperparametreler:** lr 1e-4, weight decay 0,05, label smoothing 0,1, drop-path 0.

**Optuna:** 4 parametre aranır: lr [1e-5, 1e-3] (log), weight decay [1e-6, 1e-1] (log), label smoothing [0, 0,2],
drop-path [0, 0,3]. İlk 10 deneme `RandomSampler(seed=0)` ile üretilir (üç modelde birebir aynı), sonrası çok
değişkenli TPE. Budayıcı `PatientPruner(MedianPruner)`. Model başına 30 deneme × 15 epoch, hedef doğrulama
macro-F1. En iyi 3 deneme 100 epoch'ta yeniden eğitilir, doğrulamada en iyisi seçilir ve **test setinde yalnızca
kazanan, bir kez** değerlendirilir. Arama her veri kolunda ayrı yapıldı.

### 2.5 Deney koşulları

| Koşul | Veri | Hiperparametreler | Klasör |
|---|---|---|---|
| **A** | İşlenmemiş | Sabit | [`experiments/A_original_fixed/`](experiments/A_original_fixed/) |
| **B** | Parlaması giderilmiş | Sabit | [`experiments/B_processed_fixed/`](experiments/B_processed_fixed/) |
| **C** | İşlenmemiş | Optuna (işlenmemiş veride aranmış) | [`experiments/C_original_optuna/`](experiments/C_original_optuna/) |
| **D** | Parlaması giderilmiş | Optuna (işlenmiş veride aranmış) | [`experiments/D_processed_optuna/`](experiments/D_processed_optuna/) |

| Karşılaştırma | Neyi ölçer |
|---|---|
| B − A | Veri etkisi, sabit hiperparametrelerle (en temiz karşılaştırma) |
| D − C | Veri etkisi, her kolda ayrı aranmış hiperparametrelerle (aramanın oynaklığını da içerir) |
| C − A, D − B | Hiperparametre aramasının etkisi |

> Makale raporunda planlanan **E** koşulu (işlenmiş veri + C'nin hiperparametreleri) çalıştırılmadı; bkz. [Kısıtlar](#5-kısıtlar).

### 2.6 İstatistiksel yöntem

Her koşul tek eğitim (tohum 0) olduğundan belirsizlik **test görüntüleri üzerinden** ölçüldü
([`analysis/istatistiksel_analiz.py`](analysis/istatistiksel_analiz.py)):

- Koşul başına macro-F1 için **bootstrap %95 güven aralığı** (10.000 tekrar).
- İki koşulun farkı için **eşleştirilmiş bootstrap** (iki koşul da aynı yeniden örneklenmiş görüntülerle).
- **McNemar kesin testi** (yalnızca bir koşulun doğru sınıfladığı görüntüler) ve 12 ana karşılaştırma için
  **Holm düzeltmesi**.

Birincil metrik **macro-F1**'dir (test seti dengeli olduğundan doğrulukla neredeyse aynıdır).

---

## 3. Sonuçlar

### 3.1 Test başarımı (12 eğitim)

![Test macro-F1 ve %95 bootstrap güven aralıkları](analysis/figures/01_test_macro_f1_ga.png)

| Model | Koşul | Test macro-F1 [%95 GA] | Doğruluk | MCC | Macro AUC | ECE | Hata (/1200) | Doğrulama macro-F1 | En iyi epoch |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-18 | A · işlenmemiş, sabit | 91,24 [89,61–92,77] | 91,25 | 0,900 | 0,989 | 0,062 | 105 | 91,33 | 53 |
| ResNet-18 | B · giderilmiş, sabit | 93,67 [92,24–94,99] | 93,67 | 0,928 | 0,988 | 0,080 | 76 | 91,58 | 47 |
| ResNet-18 | C · işlenmemiş, Optuna | 93,65 [92,23–94,95] | 93,67 | 0,928 | 0,990 | 0,019 | 76 | 94,16 | 76 |
| ResNet-18 | D · giderilmiş, Optuna | 94,16 [92,81–95,41] | 94,17 | 0,933 | 0,995 | 0,072 | 70 | 93,83 | 62 |
| ConvNeXt V2-Tiny | A · işlenmemiş, sabit | 95,00 [93,73–96,15] | 95,00 | 0,943 | 0,991 | 0,054 | 60 | 95,24 | 53 |
| ConvNeXt V2-Tiny | B · giderilmiş, sabit | **95,34** [94,15–96,49] | 95,33 | 0,947 | 0,993 | 0,056 | **56** | 94,75 | 52 |
| ConvNeXt V2-Tiny | C · işlenmemiş, Optuna | 94,91 [93,66–96,09] | 94,92 | 0,942 | 0,991 | 0,036 | 61 | 95,49 | 34 |
| ConvNeXt V2-Tiny | D · giderilmiş, Optuna | 94,59 [93,31–95,79] | 94,58 | 0,938 | 0,994 | 0,055 | 65 | 95,41 | 90 |
| DeiT III-Small | A · işlenmemiş, sabit | 93,08 [91,58–94,43] | 93,08 | 0,921 | 0,994 | 0,056 | 83 | 94,00 | 14 |
| DeiT III-Small | B · giderilmiş, sabit | 94,16 [92,79–95,44] | 94,17 | 0,933 | 0,995 | 0,063 | 70 | 93,82 | 4 |
| DeiT III-Small | C · işlenmemiş, Optuna | 93,83 [92,41–95,10] | 93,83 | 0,930 | 0,993 | 0,099 | 74 | 94,09 | 7 |
| DeiT III-Small | D · giderilmiş, Optuna | 94,49 [93,21–95,72] | 94,50 | 0,937 | 0,989 | 0,048 | 66 | 94,66 | 81 |

Ham değerler: [`analysis/sonuclar/kosul_metrikleri.csv`](analysis/sonuclar/kosul_metrikleri.csv). Her eğitimin
karışıklık matrisi, ROC/PR eğrileri, kalibrasyon ve eğitim eğrileri
`experiments/<koşul>/<model>/results/figures/` altındadır.

### 3.2 Parlama gidermenin ve Optuna'nın etkisi (eşleştirilmiş farklar)

![Eşleştirilmiş farklar ve %95 bootstrap güven aralıkları](analysis/figures/02_eslestirilmis_farklar.png)

| Karşılaştırma | Model | Δ macro-F1 (puan) | %95 GA | Yalnız sonraki / yalnız önceki doğru | McNemar p | Holm p |
|---|---|---|---|---|---|---|
| **B − A** · veri etkisi (sabit HP) | ResNet-18 | **+2,43** | [+1,08, +3,83] | 50 / 21 | 0,001 | **0,009** |
| | ConvNeXt V2-Tiny | +0,34 | [−0,66, +1,40] | 22 / 18 | 0,636 | 1,000 |
| | DeiT III-Small | +1,08 | [−0,17, +2,38] | 38 / 25 | 0,130 | 1,000 |
| **D − C** · veri etkisi (Optuna) | ResNet-18 | +0,51 | [−0,49, +1,53] | 22 / 16 | 0,418 | 1,000 |
| | ConvNeXt V2-Tiny | −0,32 | [−1,36, +0,69] | 18 / 22 | 0,636 | 1,000 |
| | DeiT III-Small | +0,67 | [−0,61, +1,96] | 35 / 27 | 0,374 | 1,000 |
| **C − A** · Optuna etkisi (işlenmemiş) | ResNet-18 | **+2,41** | [+0,99, +3,84] | 53 / 24 | 0,001 | **0,014** |
| | ConvNeXt V2-Tiny | −0,08 | [−1,07, +0,89] | 18 / 19 | 1,000 | 1,000 |
| | DeiT III-Small | +0,75 | [−0,55, +2,11] | 39 / 30 | 0,336 | 1,000 |
| **D − B** · Optuna etkisi (giderilmiş) | ResNet-18 | +0,49 | [−0,79, +1,75] | 34 / 28 | 0,526 | 1,000 |
| | ConvNeXt V2-Tiny | −0,75 | [−1,76, +0,27] | 15 / 24 | 0,200 | 1,000 |
| | DeiT III-Small | +0,33 | [−0,82, +1,47] | 27 / 23 | 0,672 | 1,000 |

Holm düzeltmesi bu 12 karşılaştırmanın tamamına uygulandı. Ham değerler:
[`analysis/sonuclar/ana_karsilastirmalar.csv`](analysis/sonuclar/ana_karsilastirmalar.csv).

### 3.3 Mimari karşılaştırması

| Koşul | ConvNeXt − ResNet | DeiT − ResNet | ConvNeXt − DeiT |
|---|---|---|---|
| A | **+3,76** [+2,31, +5,24], Holm p < 0,001 | +1,84 [+0,15, +3,53], Holm p = 0,39 | +1,92 [+0,65, +3,27], Holm p = 0,07 |
| B | +1,68 [+0,32, +3,04], Holm p = 0,23 | +0,50 [−0,98, +1,99] | +1,18 [−0,06, +2,43] |
| C | +1,27 [+0,16, +2,41], Holm p = 0,39 | +0,18 [−1,19, +1,51] | +1,08 [−0,21, +2,42] |
| D | +0,43 [−0,65, +1,55] | +0,34 [−1,02, +1,69] | +0,10 [−1,15, +1,35] |

ConvNeXt V2 sayısal olarak her koşulda en iyisi. Ancak fark sabit hiperparametrelerde büyük (A'da ResNet'e göre
+3,8 puan, anlamlı), ayarlı ve işlenmiş koşulda (D) ise üç model arasında 0,5 puanın altına iniyor.
Ham değerler: [`analysis/sonuclar/mimari_karsilastirmalari.csv`](analysis/sonuclar/mimari_karsilastirmalari.csv).

### 3.4 Sınıf bazında etki ve hata yapısı

![Sınıf bazında F1 farkları](analysis/figures/03_sinif_f1_farklari.png)

- **12 eğitimdeki 862 hatanın %51'i özofajit ↔ normal z-çizgisi**, **%18'i dyed-lifted-polyps ↔
  dyed-resection-margins** karışmasından geliyor. Kalan dört sınıfın (çekum, pilor, polip, kolit) F1'i bütün
  koşullarda 0,93–1,00 arasında.
- ResNet-18'in B − A kazancı en çok **boyalı polip sınıflarında** (+4,8 / +5,4 puan) ve kolit/polip/çekumda.
  DeiT'in kazancı ise **özofajit ve z-çizgisinde** (+3,8 / +3,3).
- Parlama eşiklerine takılabilecek beyaz fibrin/eksüda içeren **ülseratif kolitte** başarım düşüşü görülmedi
  (Δ F1: −0,4 ile +2,4 puan).

En iyi sonucu veren eğitimin (ConvNeXt V2, koşul B) karışıklık matrisi:

<img src="experiments/B_processed_fixed/convnextv2_tiny/results/figures/original/02_karisiklik_matrisi.png" alt="ConvNeXt V2 koşul B karışıklık matrisi" width="640">

### 3.5 Parlama miktarına göre alt analiz

Test görüntüleri, parlama giderme sırasında onarılan alan oranına göre üç eşit dilime ayrıldı (sınırlar %2,03 ve
%3,84). Bu analiz keşif amaçlıdır, çoklu karşılaştırma düzeltmesi uygulanmadı.

| Model | B − A, düşük | B − A, orta | B − A, yüksek | D − C, düşük | D − C, orta | D − C, yüksek |
|---|---|---|---|---|---|---|
| ResNet-18 | **+4,50** [+2,2, +6,9] | +0,25 | +2,50 [0,0, +5,1] | +0,25 | +1,50 | −0,25 |
| ConvNeXt V2-Tiny | +0,50 | −0,25 | +0,75 | +0,25 | −0,50 | −0,75 |
| DeiT III-Small | +0,25 | +0,50 | **+2,50** [+0,5, +4,7] | −0,25 | +1,50 | +0,75 |

(Doğruluk farkı, yüzde puan, dilim başına n = 400.) Parlama giderme gerçekten parlamalı görüntüleri
düzelterek etki etseydi kazanç **yüksek** dilimde toplanırdı. Bu desen yalnızca DeiT'te ve yalnızca sabit
hiperparametrelerde görülüyor. ResNet-18'in kazancı ise en çok **düşük** parlamalı dilimde.
Ayrıntı: [`analysis/sonuclar/parlama_dilimleri.csv`](analysis/sonuclar/parlama_dilimleri.csv).

### 3.6 Optuna araması

Altı aramanın hepsinde 30 denemenin 30'u tamamlandı. **Budayıcı hiç devreye girmedi** (0 budanan deneme).

| Koşul | Model | Seçilen deneme | lr | weight decay | label smoothing | drop-path | Arama (15 ep) | Doğrulama (100 ep) | Test |
|---|---|---|---|---|---|---|---|---|---|
| C | ResNet-18 | #19 (2. sıra) | 8,0e-4 | 5,2e-6 | 0,041 | 0,021 | 93,07 | 94,16 | 93,65 |
| C | ConvNeXt V2-Tiny | #13 (2. sıra) | 6,6e-5 | 3,7e-3 | 0,017 | 0,167 | 95,08 | 95,49 | 94,91 |
| C | DeiT III-Small | #17 (3. sıra) | 2,9e-5 | 2,1e-3 | 0,150 | 0,061 | 93,99 | 94,09 | 93,83 |
| D | ResNet-18 | #5 (1. sıra) | 9,1e-4 | 9,9e-3 | 0,092 | 0,234 | 93,50 | 93,83 | 94,16 |
| D | ConvNeXt V2-Tiny | #12 (1. sıra) | 1,7e-4 | 6,3e-4 | 0,125 | 0,298 | 95,50 | 95,41 | 94,59 |
| D | DeiT III-Small | #15 (2. sıra) | 2,9e-5 | 1,6e-5 | 0,096 | 0,053 | 94,25 | 94,66 | 94,49 |

- **Öğrenme oranı modele özgü:** ResNet-18 sabit değerin (1e-4) 8–9 katını (8–9e-4), DeiT III yaklaşık üçte birini
  (~3e-5) seçti. ConvNeXt V2 ise sabit değere yakın kaldı (0,7–1,7e-4). Bu, Optuna'nın neden en çok ResNet-18'e,
  hiç ConvNeXt'e yaramadığını açıklıyor.
- Üç adayın arama değerleri birbirine çok yakındı (fark < 0,5 puan). 15 epoch'luk aramada birinci olan deneme,
  100 epoch'luk son eğitimde 6 aramanın 4'ünde birinciliği kaybetti.
- Arama grafikleri (geçmiş, parametre önemi, son eğitim): `experiments/{C,D}_*/<model>/results/optuna/`.

---

## 4. Sonuçların değerlendirilmesi

**1. Parlama giderme, iyi ayarlanmış modellerde ölçülebilir bir fark yaratmadı.** Her kolda ayrı Optuna
araması yapılan koşullarda (D − C) farklar −0,32 ile +0,67 puan arasında. %95 güven aralıkları birlikte
yaklaşık **−1,4 ile +2,0 puan** aralığını kapsıyor. Yani bu deney düzeninde parlama giderme, macro-F1'i büyük
olasılıkla 2 puandan fazla değiştirmiyor. "Fark yoktur" değil, **"bu deneyle anlamlı fark bulunamadı ve olası
etkinin üst sınırı küçüktür"** denmelidir.

**2. Tek anlamlı veri etkisi (ResNet-18, B − A: +2,43, Holm p = 0,009) büyük olasılıkla parlamanın kendisinden
kaynaklanmıyor.** Bunu dört gözlem destekliyor:
- **Doğrulama setinde tekrar etmiyor:** Aynı iki modelin doğrulama macro-F1'i 91,33 → 91,58 (+0,25). Test seti
  ile aynı büyüklükteki bağımsız bir sette kazanç yok.
- **Parlama miktarıyla orantılı değil:** Kazanç en az parlamalı dilimde en büyük (+4,5), boyalı polip
  sınıflarında yoğun. Parlama mekanizması ise en çok parlamalı görüntülerde etki beklerdi.
- **Ayarlanınca kayboluyor:** Hiperparametreler aranınca fark +0,51'e (anlamsız) iniyor. Sabit
  hiperparametreler ResNet-18 için uygun değildi (öğrenme oranı ~8 kat düşük). Optuna kazancı (C − A: +2,41)
  ise hem doğrulamada (+2,83) hem testte görülüyor; bu daha güvenilir bir etki.
- **Tek tohum:** Bootstrap ve McNemar yalnızca test örneklemesinden gelen belirsizliği ölçer; aynı ayarla iki
  eğitim arasındaki farkı (başlatma, veri sırası, GPU belirlenimsizliği) ölçmez. Az ayarlanmış bir modelde iki
  eğitim arasında 1–2 puanlık fark olağandır.

**3. Mimariler arasında yön farkı var ama anlamlı değil.** DeiT III iki karşılaştırmada da pozitif yönde
(+1,08 ve +0,67) ve sabit hiperparametrelerde kazancı yüksek parlamalı görüntülerde ve özofajit/z-çizgisinde
yoğunlaşıyor. Bu, "parlama giderme yama tabanlı modele küçük bir katkı yapabilir" hipotezini **destekleyebilecek
ama doğrulamayan** bir işaret: doğrulama setinde DeiT'in farkı −0,18 ve +0,57. ConvNeXt V2 parlama gidermeden
pratikte etkilenmedi (+0,34 / −0,32). "Transformer'lar yerel örtmelere daha dayanıklıdır, bu yüzden parlama
giderme CNN'lere daha çok yarar" beklentisi verilerle desteklenmedi. En güçlü CNN (ConvNeXt V2) en az etkilenen model oldu.

**4. Model seçimi ve ayar, ön işlemeden daha belirleyici.** Sabit hiperparametrelerde ConvNeXt V2, ResNet-18'i
3,8 puan geçiyor; bu, parlama gidermenin herhangi bir etkisinden büyük. Ayarlanmış ve işlenmiş koşulda üç
model arasındaki fark 0,5 puanın altına iniyor. Optuna'nın maliyeti ise yüksek: model başına
30 × 15 + 3 × 100 = **750 epoch**, yani tek bir sabit eğitimin (100 epoch) 7,5 katı. Bu maliyet yalnızca
başlangıç ayarı uygun olmayan modelde (ResNet-18) karşılığını verdi. ConvNeXt V2'de sabit ayarlar zaten
en iyi ayarlarla aynı düzeydeydi (C − A: −0,08).

**5. Kalan hatalar parlamayla ilgili değil, görsel olarak zor sınırlarda.** Hataların %69'u iki çiftte:
özofajit ↔ normal z-çizgisi (hafif özofajit ile normal geçiş bölgesi görsel olarak çok yakındır) ve boyalı
kaldırılmış polip ↔ boyalı rezeksiyon sınırı (ikisi de aynı boyalı mukoza görünümünü paylaşır). Bu sınırları
iyileştirmek için daha yüksek çözünürlük (224 px'te ince doku ayrıntısı kaybolur), sınıfa özgü veri artırma veya
çok ölçekli girdi, parlama gidermeden daha umut verici görünüyor.

**6. Kalibrasyon ayrı bir eksen.** ECE 0,019–0,099 arasında değişiyor ve büyük ölçüde seçilen label smoothing
değerini izliyor (en düşük ECE: label smoothing 0,041 olan ResNet-18 C; en yüksek: 0,150 olan DeiT C). Arama
hedefi macro-F1 olduğu için kalibrasyon optimize edilmedi. Klinik kullanımda olasılıklar önemliyse sıcaklık
ölçekleme (temperature scaling) gibi bir son kalibrasyon adımı önerilir.

**Pratik sonuç:** Modern, ImageNet-22k ön eğitimli bir model ve makul hiperparametrelerle, Kvasir v2 sınıflandırması
için küçük parlamaları gidermek gerekli bir ön işleme adımı görünmüyor. Kaynaklar mimari seçimine ve
hiperparametre ayarına (özellikle öğrenme oranına) ayrıldığında daha büyük kazanç sağlanıyor.

## 5. Kısıtlar

- **Tek tohum, tek bölme:** Her koşul bir eğitimdir. Güven aralıkları eğitim rastgeleliğini içermez. Etkiyi kesin
  ölçmek için koşul başına birkaç tohum (ör. 5) ve tohumlar üzerinden eşleştirilmiş karşılaştırma gerekir.
- **E koşulu çalıştırılmadı:** D − C farkı hem veri etkisini hem iki ayrı aramanın şans farkını içerir. Saf veri
  etkisi için işlenmiş veride C'nin hiperparametreleriyle bir eğitim (E) gerekir.
- **Karma hassasiyet farkı:** Sabit koşullar (A, B) fp16, Optuna koşulları (C, D) bf16 ile eğitildi. Bu,
  C − A ve D − B karşılaştırmalarına küçük bir ek fark katabilir. Veri karşılaştırmaları (B − A, D − C) kendi
  içinde tutarlıdır.
- **Doğrulama iyimser:** Arama, aday seçimi ve en iyi epoch seçimi aynı doğrulama setine bakar. Tarafsız tahmin
  yalnızca test skorudur.
- **Yalnızca küçük parlamalar:** Görüntü alanının yaklaşık %0,6'sından büyük parlak alanlar iki kolda da aynen
  kalır. Parlama tespiti, işaretleme olmadığı için yalnızca nitel olarak doğrulandı.
- **224 px girdi:** Görüntüler küçültüldüğünde küçük parlamaların görünürlüğü de azalır; bu, etkinin küçük
  çıkmasının nedenlerinden biri olabilir.
- **Budayıcı etkisizdi:** Bütün denemeler 15 epoch tamamlandı; arama bütçesi tasarlanan ile aynı kaldı ama
  budama kazancı olmadı.
- **Çözünürlük–sınıf ilişkisi:** 1280×1024 görüntüler çoğunlukla özofajit, pilor ve z-çizgisi sınıflarındadır.
  Bu yüzden sonuçlar sınıf bazında da raporlandı.

## 6. Depo yapısı

```
kvasir-specular-reflection-study/
├── README.md                    # bu dosya
├── LICENSE                      # MIT
├── requirements.txt             # birleşik bağımlılıklar
├── .github/workflows/ci.yml     # her push/PR'da: kaynakları derle + analizi yeniden üret ve karşılaştır
├── data/                        # bölme meta verileri + bölmeyi uygulama betiği (görüntüler git dışı)
├── preprocessing/               # parlama giderme kodu, ekran yazısı haritaları, önce/sonra örnekleri
├── models/                      # EĞİTİLMEMİŞ kod (her klasör kendi başına çalışır)
│   ├── fixed_hparams/           #   sabit hiperparametre: resnet18/ convnextv2_tiny/ deit3_small/
│   └── optuna/                  #   Optuna araması:      resnet18/ convnextv2_tiny/ deit3_small/
├── experiments/                 # EĞİTİLMİŞ 12 çalışmanın çıktıları (ağırlıklar hariç)
│   ├── A_original_fixed/        #   <model>/config.yaml, results/, outputs/, <model>_*optuna.json, calisma_logu.txt
│   ├── B_processed_fixed/
│   ├── C_original_optuna/       #   + results/optuna/ (trials.csv, grafikler), outputs/optuna/*.db (Optuna study)
│   └── D_processed_optuna/
├── analysis/                    # koşullar arası istatistiksel analiz (betik, CSV'ler, grafikler)
└── docs/makale_hazirlik_raporu.html   # yöntem, gerekçeler, makale taslağı
```

Her model klasörünün kendi `README.md`'si (kurallar, `config.yaml` referansı, modele özgü notlar, sorun giderme)
ayrıntılı teknik belgedir. Bu belgeler özgün klasör adlarıyla yazıldı; eşleşme aşağıdadır.

<details>
<summary>Özgün klasör adları → depodaki yerleri</summary>

| Özgün klasör | Depodaki yeri |
|---|---|
| `Resnet-18`, `ConvNeXt`, `DeiT III Small` | `models/fixed_hparams/{resnet18, convnextv2_tiny, deit3_small}` |
| `Resnet-18 Optuna`, `ConvNeXt Optuna`, `DeiT III Small Optuna` | `models/optuna/{resnet18, convnextv2_tiny, deit3_small}` |
| `giderimsiz optunasız eğitilmiş modeller` | `experiments/A_original_fixed/` |
| `giderimli optunasız eğitilmiş modeller` | `experiments/B_processed_fixed/` |
| `giderimsiz optunalı eğitilmiş modeller` | `experiments/C_original_optuna/` |
| `giderimli optunalı eğitilmiş modeller` | `experiments/D_processed_optuna/` |
| `guvenli/` | `preprocessing/` (+ `docs/makale_hazirlik_raporu.html`) |
| `kvasir_split/`, `islenmis_split/` | `data/kvasir_split/`, `data/islenmis_split/` (git dışı; meta veriler `data/` altında) |

Eğitilmiş klasörlerdeki `src/` ve `scripts/` kodu `models/` altındakiyle birebir aynı olduğu için yinelenmedi;
deneyler arasında yalnızca `config.yaml` (veri yolları, karma hassasiyet) farklıdır ve her deneyin kendi
`config.yaml`'ı `experiments/` altında saklanır. Eğitimden önceki `_smoke` deneme çalıştırmaları alınmadı.
</details>

> **"original" adı hakkında:** Kod iki veri kolunu (`original`, `processed`) aynı çalışmada destekler. Ancak
> deneylerde parlaması giderilmiş veri, ayrı çıktı klasörleriyle **`original` kolunun yoluna** verilerek
> çalıştırıldı (B ve D). Bu yüzden B ve D'deki dosya ve grafik adlarında da `original` geçer. Hangi verinin
> kullanıldığı her deneyin `config.yaml` ve `results/<run_id>/metrics.json → test_split_dir` alanında yazılıdır
> (`kvasir_split` = işlenmemiş, `islenmis_split` = parlaması giderilmiş).

## 7. Kurulum ve yeniden üretim

### 7.1 Ortam

Python 3.11 veya üstü ve CUDA destekli bir GPU (bf16/fp16) gerekir. Yalnızca istatistiksel analiz için GPU
gerekmez.

```powershell
git clone https://github.com/EmircanOzkaya17/kvasir-specular-reflection-study.git
cd kvasir-specular-reflection-study
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 7.2 Veri

```powershell
python data/bolmeyi_uygula.py --kaynak data/kvasir-dataset-v2 --hedef data/kvasir_split
python preprocessing/parlama_giderme.py tum-veri --girdi data/kvasir_split --cikti data/islenmis_split
```

Kvasir v2'nin indirilmesi ve ayrıntılar için: [`data/README.md`](data/README.md).

### 7.3 Bir modeli eğitme (sabit hiperparametre, koşul A / B)

Her model klasörü bağımsızdır; komutlar o klasörün içinden çalıştırılır. Önce `config.yaml` içindeki veri yollarını
yazın (göreli yollar klasöre göre çözülür):

```yaml
data:
  train_path: ../../../data/kvasir_split/train      # koşul B için: ../../../data/islenmis_split/train
  val_path:   ../../../data/kvasir_split/val
  test_path:  ../../../data/kvasir_split/test
```

```powershell
cd models/fixed_hparams/convnextv2_tiny
python scripts/check_setup.py
python scripts/train.py --step smoke
python scripts/train.py --step train
python scripts/test.py
```

Raporlanan sonuçlar `amp_dtype: fp16` ile üretildi (şablonda `bf16`). Birebir tekrar için ilgili
`experiments/<koşul>/<model>/config.yaml` dosyasını esas alın. İki kolu ayrı klasörlerde çalıştırın; aynı
klasörde iki kol çalıştırmak `outputs/` çakışmasına yol açar.

### 7.4 Optuna ile (koşul C / D)

```powershell
cd models/optuna/convnextv2_tiny
python scripts/check_setup.py
python scripts/tune.py --step smoke
python scripts/tune.py --step search     # 30 deneme × 15 epoch; kesilirse aynı komut kaldığı yerden sürer
python scripts/tune.py --step report     # isteğe bağlı: arama raporu (results/optuna/)
python scripts/tune.py --step final      # en iyi 3 aday × 100 epoch, doğrulamaya göre seçim
python scripts/test.py                   # yalnızca seçilen aday, test setinde bir kez
```

Colab'da çalıştırırken `output.optuna_work_dir` için `/content` altında bir yol verin (SQLite study yerel diskte
çalışır, her denemeden sonra `optuna_dir`'e yedeklenir). Ayrıntılar: `models/optuna/<model>/README.md`.

### 7.5 İstatistiksel analiz

GPU veya ağırlık gerekmez; `experiments/` altındaki `predictions.csv` dosyalarını okur:

```powershell
python analysis/istatistiksel_analiz.py
```

Çıktılar: `analysis/sonuclar/` (CSV + `ozet.md`) ve `analysis/figures/`. Betik, yeniden hesapladığı macro-F1 ve
doğruluk değerlerinin her çalışmanın `metrics.json` dosyasıyla aynı olduğunu da denetler.

## 8. Eğitilmiş ağırlıklar

Ağırlık dosyaları GitHub'ın 100 MB dosya sınırını aştığı için depoda değil, **[v1.0.0 sürümünde](https://github.com/EmircanOzkaya17/kvasir-specular-reflection-study/releases/tag/v1.0.0)**
yayımlanır (12 dosya, toplam ~2,8 GB, bütünlük denetimi için `SHA256SUMS.txt`). Her dosya, deneyin test
edilen `best.pt` checkpoint'idir: model ağırlıklarının yanında optimizer ve çizelge durumunu, `label_map`,
`timm_id` ve `common_config_hash` bilgisini de içerir.

```powershell
gh release download v1.0.0 --repo EmircanOzkaya17/kvasir-specular-reflection-study --pattern "C_original_optuna_convnextv2_tiny.pt"
```

`scripts/test.py` ile yeniden değerlendirmek için dosyayı `best.pt` adıyla aşağıdaki yola koyun:

| Sürüm dosyası | `experiments/<koşul>/<model>/` altındaki yol | Boyut |
|---|---|---|
| `A_original_fixed_{resnet18, convnextv2_tiny, deit3_small}.pt` | `outputs/fold0/original/seed0/best.pt` | 128 · 319 · 248 MB |
| `B_processed_fixed_{resnet18, convnextv2_tiny, deit3_small}.pt` | `outputs/fold0/original/seed0/best.pt` | 128 · 319 · 248 MB |
| `C_original_optuna_resnet18.pt` | `outputs/fold0/original/final/rank2_trial019/best.pt` | 128 MB |
| `C_original_optuna_convnextv2_tiny.pt` | `outputs/fold0/original/final/rank2_trial013/best.pt` | 319 MB |
| `C_original_optuna_deit3_small.pt` | `outputs/fold0/original/final/rank3_trial017/best.pt` | 248 MB |
| `D_processed_optuna_resnet18.pt` | `outputs/fold0/original/final/rank1_trial005/best.pt` | 128 MB |
| `D_processed_optuna_convnextv2_tiny.pt` | `outputs/fold0/original/final/rank1_trial012/best.pt` | 319 MB |
| `D_processed_optuna_deit3_small.pt` | `outputs/fold0/original/final/rank2_trial015/best.pt` | 248 MB |

Tek bir görüntü için tahmin (eğitimdeki değerlendirme dönüşümüyle aynı):

```python
import timm, torch
from PIL import Image
from torchvision import transforms as T

ckpt = torch.load("best.pt", map_location="cpu", weights_only=False)
idx2cls = {i: c for c, i in ckpt["label_map"].items()}
model = timm.create_model(ckpt["timm_id"], pretrained=False, num_classes=len(idx2cls))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

tf = T.Compose([
    T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC, antialias=True),  # squash, kırpma yok
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
x = tf(Image.open("goruntu.jpg").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    prob = model(x).float().softmax(1)[0]
print(idx2cls[int(prob.argmax())], f"{prob.max():.3f}")
```

B ve D koşulundaki modeller parlaması giderilmiş görüntülerle eğitildi; bunlara girdi vermeden önce görüntüyü
`preprocessing/parlama_giderme.py` ile işleyin.

## 9. Ortam

| | Raporlanan eğitimler | Yerel doğrulama |
|---|---|---|
| Donanım | Google Colab, NVIDIA L4 | Windows 11, RTX 4060 Laptop (8 GB) |
| Python | 3.13.18 | 3.11.9 |
| PyTorch | 2.14.1+cu130 | 2.5.1+cu121 |
| timm / Optuna | 1.0.31 / 4.9.0 | 1.0.31 / 4.9.0 |
| Karma hassasiyet | fp16 (A, B) · bf16 (C, D) | bf16 |

Tekrarlanabilirlik için her çalışmanın klasöründe `resolved_config.yaml` (mutlak yollar, ortam bilgisi,
`common_config_hash`), `train_log.csv` ve `run_summary.json` bulunur. Optuna study'leri SQLite dosyası olarak
`experiments/{C,D}_*/<model>/outputs/optuna/` altındadır.

## 10. Atıf

Kvasir v2 veri setini kullanırken özgün yayına atıf verin:

> Pogorelov, K., Randel, K. R., Griwodz, C., Eskeland, S. L., de Lange, T., Johansen, D., Spampinato, C.,
> Dang-Nguyen, D.-T., Lux, M., Schmidt, P. T., Riegler, M., Halvorsen, P. *KVASIR: A Multi-Class Image Dataset
> for Computer Aided Gastrointestinal Disease Detection.* Proceedings of the 8th ACM Multimedia Systems
> Conference (MMSys), 2017, s. 164–169.

Kvasir v2 görüntüleri araştırma ve eğitim amaçlı kullanım koşullarıyla yayımlanır; bu yüzden veri seti depoya
konmadı. `preprocessing/ornek_ciktilar/` altındaki 40 örnek görüntü yalnızca yöntemi göstermek içindir.

## 11. Lisans

Kod [MIT lisansı](LICENSE) ile yayımlanır. Kvasir v2 görüntüleri ve onlardan türetilen görseller bu lisansın
kapsamında değildir; veri setinin kendi kullanım koşullarına tabidir.
