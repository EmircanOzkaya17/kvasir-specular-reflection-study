# İstatistiksel analiz özeti (otomatik üretildi)

n = 1200 test görüntüsü · 10000 bootstrap tekrarı (tohum 0) · %95 yüzdelik güven aralıkları

## Koşul başına test sonuçları

| Model | Koşul | Test macro-F1 (%95 GA) | Doğruluk | MCC | Macro AUC | ECE | Hata |
|---|---|---|---|---|---|---|---|
| ResNet-18 | A | 91.24 (89.61–92.77) | 91.25 | 0.9001 | 0.9892 | 0.0621 | 105 |
| ConvNeXt V2-Tiny | A | 95.00 (93.73–96.15) | 95.00 | 0.9429 | 0.9907 | 0.0538 | 60 |
| DeiT III-Small | A | 93.08 (91.58–94.43) | 93.08 | 0.9212 | 0.9942 | 0.0556 | 83 |
| ResNet-18 | B | 93.67 (92.24–94.99) | 93.67 | 0.9277 | 0.9883 | 0.0798 | 76 |
| ConvNeXt V2-Tiny | B | 95.34 (94.15–96.49) | 95.33 | 0.9467 | 0.9925 | 0.0563 | 56 |
| DeiT III-Small | B | 94.16 (92.79–95.44) | 94.17 | 0.9334 | 0.9947 | 0.0625 | 70 |
| ResNet-18 | C | 93.65 (92.23–94.95) | 93.67 | 0.9278 | 0.9904 | 0.0193 | 76 |
| ConvNeXt V2-Tiny | C | 94.91 (93.66–96.09) | 94.92 | 0.9420 | 0.9912 | 0.0365 | 61 |
| DeiT III-Small | C | 93.83 (92.41–95.10) | 93.83 | 0.9296 | 0.9930 | 0.0986 | 74 |
| ResNet-18 | D | 94.16 (92.81–95.41) | 94.17 | 0.9335 | 0.9949 | 0.0723 | 70 |
| ConvNeXt V2-Tiny | D | 94.59 (93.31–95.79) | 94.58 | 0.9381 | 0.9942 | 0.0549 | 65 |
| DeiT III-Small | D | 94.49 (93.21–95.72) | 94.50 | 0.9373 | 0.9885 | 0.0484 | 66 |

## Ana karşılaştırmalar (Δ macro-F1, yüzde puan)

| Karşılaştırma | Model | Δ macro-F1 | %95 GA | Yalnız sonraki doğru / yalnız önceki doğru | McNemar p | Holm p |
|---|---|---|---|---|---|---|
| B − A (Veri etkisi (sabit HP)) | ResNet-18 | +2.43 | [+1.08, +3.83] | 50 / 21 | 0.001 | 0.009 |
| B − A (Veri etkisi (sabit HP)) | ConvNeXt V2-Tiny | +0.34 | [-0.66, +1.40] | 22 / 18 | 0.636 | 1.000 |
| B − A (Veri etkisi (sabit HP)) | DeiT III-Small | +1.08 | [-0.17, +2.38] | 38 / 25 | 0.130 | 1.000 |
| D − C (Veri etkisi (her kolda ayrı Optuna)) | ResNet-18 | +0.51 | [-0.49, +1.53] | 22 / 16 | 0.418 | 1.000 |
| D − C (Veri etkisi (her kolda ayrı Optuna)) | ConvNeXt V2-Tiny | -0.32 | [-1.36, +0.69] | 18 / 22 | 0.636 | 1.000 |
| D − C (Veri etkisi (her kolda ayrı Optuna)) | DeiT III-Small | +0.67 | [-0.61, +1.96] | 35 / 27 | 0.374 | 1.000 |
| C − A (Optuna etkisi (işlenmemiş veri)) | ResNet-18 | +2.41 | [+0.99, +3.84] | 53 / 24 | 0.001 | 0.014 |
| C − A (Optuna etkisi (işlenmemiş veri)) | ConvNeXt V2-Tiny | -0.08 | [-1.07, +0.89] | 18 / 19 | 1.000 | 1.000 |
| C − A (Optuna etkisi (işlenmemiş veri)) | DeiT III-Small | +0.75 | [-0.55, +2.11] | 39 / 30 | 0.336 | 1.000 |
| D − B (Optuna etkisi (parlaması giderilmiş veri)) | ResNet-18 | +0.49 | [-0.79, +1.75] | 34 / 28 | 0.526 | 1.000 |
| D − B (Optuna etkisi (parlaması giderilmiş veri)) | ConvNeXt V2-Tiny | -0.75 | [-1.76, +0.27] | 15 / 24 | 0.200 | 1.000 |
| D − B (Optuna etkisi (parlaması giderilmiş veri)) | DeiT III-Small | +0.33 | [-0.82, +1.47] | 27 / 23 | 0.672 | 1.000 |

## Mimari karşılaştırmaları (aynı koşulda, Δ macro-F1)

| Koşul | Karşılaştırma | Δ macro-F1 | %95 GA | McNemar p | Holm p |
|---|---|---|---|---|---|
| A | ConvNeXt V2-Tiny − ResNet-18 | +3.76 | [+2.31, +5.24] | 0.000 | 0.000 |
| A | DeiT III-Small − ResNet-18 | +1.84 | [+0.15, +3.53] | 0.043 | 0.385 |
| A | ConvNeXt V2-Tiny − DeiT III-Small | +1.92 | [+0.65, +3.27] | 0.006 | 0.065 |
| B | ConvNeXt V2-Tiny − ResNet-18 | +1.68 | [+0.32, +3.04] | 0.022 | 0.225 |
| B | DeiT III-Small − ResNet-18 | +0.50 | [-0.98, +1.99] | 0.586 | 1.000 |
| B | ConvNeXt V2-Tiny − DeiT III-Small | +1.18 | [-0.06, +2.43] | 0.087 | 0.609 |
| C | ConvNeXt V2-Tiny − ResNet-18 | +1.27 | [+0.16, +2.41] | 0.044 | 0.385 |
| C | DeiT III-Small − ResNet-18 | +0.18 | [-1.19, +1.51] | 0.905 | 1.000 |
| C | ConvNeXt V2-Tiny − DeiT III-Small | +1.08 | [-0.21, +2.42] | 0.142 | 0.852 |
| D | ConvNeXt V2-Tiny − ResNet-18 | +0.43 | [-0.65, +1.55] | 0.551 | 1.000 |
| D | DeiT III-Small − ResNet-18 | +0.34 | [-1.02, +1.69] | 0.720 | 1.000 |
| D | ConvNeXt V2-Tiny − DeiT III-Small | +0.10 | [-1.15, +1.35] | 1.000 | 1.000 |

## Parlama miktarına göre doğruluk farkı (onarım maskesi oranı sınırları: 2.03% ve 3.84%)

| Karşılaştırma | Model | Dilim | n | Doğruluk önce → sonra | Δ | %95 GA | McNemar p |
|---|---|---|---|---|---|---|---|
| B − A | ResNet-18 | düşük | 400 | 90.00 → 94.50 | +4.50 | [+2.20, +6.90] | 0.000 |
| B − A | ResNet-18 | orta | 400 | 94.25 → 94.50 | +0.25 | [-1.97, +2.50] | 1.000 |
| B − A | ResNet-18 | yüksek | 400 | 89.50 → 92.00 | +2.50 | [+0.00, +5.08] | 0.075 |
| B − A | ConvNeXt V2-Tiny | düşük | 400 | 95.25 → 95.75 | +0.50 | [-1.04, +2.07] | 0.754 |
| B − A | ConvNeXt V2-Tiny | orta | 400 | 96.25 → 96.00 | -0.25 | [-1.90, +1.34] | 1.000 |
| B − A | ConvNeXt V2-Tiny | yüksek | 400 | 93.50 → 94.25 | +0.75 | [-1.33, +2.91] | 0.648 |
| B − A | DeiT III-Small | düşük | 400 | 94.00 → 94.25 | +0.25 | [-2.04, +2.61] | 1.000 |
| B − A | DeiT III-Small | orta | 400 | 94.25 → 94.75 | +0.50 | [-1.79, +2.80] | 0.832 |
| B − A | DeiT III-Small | yüksek | 400 | 91.00 → 93.50 | +2.50 | [+0.50, +4.66] | 0.031 |
| D − C | ResNet-18 | düşük | 400 | 95.25 → 95.50 | +0.25 | [-1.40, +1.87] | 1.000 |
| D − C | ResNet-18 | orta | 400 | 93.75 → 95.25 | +1.50 | [+0.00, +3.14] | 0.109 |
| D − C | ResNet-18 | yüksek | 400 | 92.00 → 91.75 | -0.25 | [-2.27, +1.79] | 1.000 |
| D − C | ConvNeXt V2-Tiny | düşük | 400 | 95.25 → 95.50 | +0.25 | [-1.42, +1.92] | 1.000 |
| D − C | ConvNeXt V2-Tiny | orta | 400 | 95.75 → 95.25 | -0.50 | [-2.06, +1.02] | 0.754 |
| D − C | ConvNeXt V2-Tiny | yüksek | 400 | 93.75 → 93.00 | -0.75 | [-2.87, +1.35] | 0.648 |
| D − C | DeiT III-Small | düşük | 400 | 95.25 → 95.00 | -0.25 | [-2.37, +1.85] | 1.000 |
| D − C | DeiT III-Small | orta | 400 | 93.50 → 95.00 | +1.50 | [-0.72, +3.70] | 0.263 |
| D − C | DeiT III-Small | yüksek | 400 | 92.75 → 93.50 | +0.75 | [-1.58, +3.10] | 0.678 |
