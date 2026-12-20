"""Sınıflandırma metrikleri. Birincil metrik: macro-F1 (scikit-learn)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> dict[str, Any]:
    """macro-F1, doğruluk, sınıf başına F1 ve karışıklık matrisi.

    labels=range(num_classes) verilir; böylece bir sınıf hiç tahmin edilmese bile F1'i 0 sayılır
    (zero_division=0) ve macro ortalama her zaman sınıf sayısı üzerinden alınır.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(num_classes))
    if y_true.size == 0:
        raise ValueError("Metrik için hiç örnek yok (boş doğrulama kümesi?)")
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": [float(x) for x in per_class],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n": int(y_true.size),
    }


def chance_level_macro_f1(num_classes: int) -> float:
    """Dengeli sınıflarda rastgele tahminin beklenen macro-F1'i (yaklaşık 1/K)."""
    return 1.0 / num_classes


class MeanMeter:
    """Ağırlıklı ortalama (ör. örnek sayısına göre kayıp ortalaması)."""

    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += int(n)

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else float("nan")
