"""Test değerlendirmesi: tahmin üretimi, metrikler ve ortak çıktı şeması yazıcıları.

Test seti yalnızca scripts/test.py üzerinden, son eğitim bitip outputs/fold<id>/final_selection.json yazıldıktan
sonra ve yalnızca seçilen adayın checkpoint'i için bir kez okunur. Test sonucuna bakılarak hiçbir ayar veya
checkpoint seçimi değiştirilmez.

Bu dosya üç model klasöründe birebir aynıdır.

Metrikler:
  * Etiket tabanlı: macro-F1 (birincil), accuracy, balanced accuracy, MCC, sınıf başına P/R/F1, karışıklık matrisi.
  * Olasılık tabanlı: macro ROC-AUC (bire-karşı-hepsi), macro average precision, log loss, Brier, ECE
    (CALIBRATION_BINS eşit genişlikte kutu, en yüksek olasılığa göre).
  * Eğriler: ROC (FPR ızgarası) ve PR (recall ızgarası; enterpolasyonlu precision) sınıf başına ve macro,
    güvenilirlik kutuları (sayım, güven toplamı, doğru toplamı). Izgara CURVE_GRID_POINTS noktadır; tohumlar ve
    modeller aynı ızgarada olduğundan ortalaması alınabilir.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader

from .data import ClassFolderDataset
from .utils import write_json

# results/runs.csv sütunları (dört projede aynı ad ve sıra)
RUNS_CSV_COLUMNS = (
    "run_id", "model_key", "timm_id", "n_params", "fold_id", "arm", "seed", "lr", "weight_decay",
    "label_smoothing", "drop_path_rate", "batch_size", "epochs", "common_config_hash", "best_epoch",
    "val_macro_f1", "test_macro_f1", "test_accuracy", "test_balanced_accuracy", "test_mcc", "n_test",
    "checkpoint_path", "timm_version", "torch_version",
)
SUMMARY_CSV_COLUMNS = (
    "arm", "n_runs", "seeds", "test_macro_f1_mean", "test_macro_f1_std", "test_accuracy_mean", "test_accuracy_std",
)
PER_CLASS_CSV_COLUMNS = ("class", "idx", "precision", "recall", "f1", "support", "auc", "average_precision")
DIFF_ROW_NAME = "processed_minus_original"

CURVE_GRID_POINTS = 101  # ROC (FPR) ve PR (recall) eğrileri için ortak ızgara: 0, 0.01, ..., 1
CALIBRATION_BINS = 15    # güvenilirlik diyagramı ve ECE için eşit genişlikte kutu sayısı
_PROB_EPS = 1e-12        # log loss'ta log(0)'ı önlemek için alt sınır


def make_run_id(model_key: str, fold_id: int, arm: str, seed: int) -> str:
    return f"{model_key}_fold{fold_id}_{arm}_seed{seed}"


def curve_grid(points: int = CURVE_GRID_POINTS) -> np.ndarray:
    return np.linspace(0.0, 1.0, points)


# ---------------------------------------------------------------------------
# Tahmin
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, dataset: ClassFolderDataset, device: torch.device,
            amp_dtype: torch.dtype | None) -> dict[str, Any]:
    """Bütün kümeyi bir kez geçer; göreli yol, gerçek etiket, tahmin ve softmax olasılıkları döndürür."""
    model.eval()
    use_amp = amp_dtype is not None
    rel_paths: list[str] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    probs: list[np.ndarray] = []
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        p = F.softmax(logits.float(), dim=1).cpu().numpy()
        probs.append(p)
        y_pred.extend(p.argmax(axis=1).tolist())
        y_true.extend(y.tolist())
        rel_paths.extend(dataset.samples[int(i)].rel_path for i in idx.tolist())
    all_probs = np.concatenate(probs, axis=0) if probs else np.zeros((0, 0))
    if not np.isfinite(all_probs).all():
        raise RuntimeError("Test olasılıklarında sonlu olmayan değer var")
    return {"rel_paths": rel_paths, "y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred), "probs": all_probs}


# ---------------------------------------------------------------------------
# Metrikler
# ---------------------------------------------------------------------------


def _interpolated_precision(grid: np.ndarray, recall: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Recall ızgarasında enterpolasyonlu precision: p(r) = max{precision_i : recall_i >= r}."""
    order = np.argsort(recall, kind="stable")
    r = recall[order]
    p = precision[order]
    envelope = np.maximum.accumulate(p[::-1])[::-1]
    pos = np.clip(np.searchsorted(r, grid, side="left"), 0, len(r) - 1)
    return envelope[pos]


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def compute_probability_metrics(y_true: np.ndarray, probs: np.ndarray, num_classes: int, *,
                                n_bins: int = CALIBRATION_BINS,
                                grid_points: int = CURVE_GRID_POINTS) -> dict[str, Any]:
    """Olasılık tabanlı metrikler ve eğriler.

    Test kümesinde hiç örneği olmayan (ya da yalnızca o sınıftan oluşan) bir sınıf için AUC/AP tanımsızdır;
    o sınıf None olarak yazılır ve macro ortalamaya girmez.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape != (y.size, num_classes):
        raise ValueError(f"Olasılık matrisi şekli {p.shape}, beklenen ({y.size}, {num_classes})")
    if not np.isfinite(p).all():
        raise ValueError("Olasılık matrisinde sonlu olmayan değer var")
    n = y.size
    grid = curve_grid(grid_points)

    per_auc: list[float | None] = []
    per_ap: list[float | None] = []
    roc_tpr: list[list[float] | None] = []
    pr_prec: list[list[float] | None] = []
    for k in range(num_classes):
        pos = y == k
        if pos.all() or not pos.any():
            per_auc.append(None)
            per_ap.append(None)
            roc_tpr.append(None)
            pr_prec.append(None)
            continue
        score = p[:, k]
        per_auc.append(float(roc_auc_score(pos, score)))
        per_ap.append(float(average_precision_score(pos, score)))
        fpr, tpr, _ = roc_curve(pos, score)
        roc_tpr.append(np.interp(grid, fpr, tpr).tolist())
        prec, rec, _ = precision_recall_curve(pos, score)
        pr_prec.append(_interpolated_precision(grid, rec, prec).tolist())

    valid = [k for k in range(num_classes) if roc_tpr[k] is not None]
    roc_macro = np.mean([roc_tpr[k] for k in valid], axis=0).tolist() if valid else None
    pr_macro = np.mean([pr_prec[k] for k in valid], axis=0).tolist() if valid else None

    # Güvenilirlik (en yüksek olasılık = güven). Kutu i: (i/n_bins, (i+1)/n_bins]
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    count = np.bincount(bin_idx, minlength=n_bins)
    sum_conf = np.bincount(bin_idx, weights=conf, minlength=n_bins)
    sum_correct = np.bincount(bin_idx, weights=correct, minlength=n_bins)
    ece = float(np.abs(sum_correct - sum_conf).sum() / n)

    log_loss = float(-np.mean(np.log(np.clip(p[np.arange(n), y], _PROB_EPS, 1.0))))
    brier = float(np.mean(np.sum((p - np.eye(num_classes)[y]) ** 2, axis=1)))

    return {
        "scalars": {
            "macro_auc_ovr": _mean_or_none(per_auc),
            "macro_average_precision": _mean_or_none(per_ap),
            "log_loss": log_loss,
            "brier": brier,
            "ece": ece,
        },
        "per_class_auc": per_auc,
        "per_class_average_precision": per_ap,
        "curves": {
            "roc_tpr_macro": roc_macro,
            "roc_tpr_per_class": roc_tpr,
            "pr_precision_macro": pr_macro,
            "pr_precision_per_class": pr_prec,
            "reliability": {
                "bins": n_bins,
                "count": count.astype(int).tolist(),
                "sum_confidence": sum_conf.tolist(),
                "sum_correct": sum_correct.tolist(),
            },
        },
    }


def compute_test_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str],
                         probs: np.ndarray | None = None) -> dict[str, Any]:
    """Etiket tabanlı metrikler; probs verilirse olasılık tabanlı metrikler ve eğriler de eklenir."""
    labels = list(range(len(classes)))
    if y_true.size == 0:
        raise ValueError("Boş test kümesi")
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out: dict[str, Any] = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "n": int(y_true.size),
        "per_class": [
            {"class": c, "idx": i, "precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
             "support": int(support[i]), "auc": None, "average_precision": None}
            for i, c in enumerate(classes)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if probs is not None:
        pm = compute_probability_metrics(y_true, probs, len(classes))
        out.update(pm["scalars"])
        for i, row in enumerate(out["per_class"]):
            row["auc"] = pm["per_class_auc"][i]
            row["average_precision"] = pm["per_class_average_precision"][i]
        out["curves"] = pm["curves"]
    return out


# ---------------------------------------------------------------------------
# Çalışma başına çıktılar: results/<run_id>/
# ---------------------------------------------------------------------------


def _csv_value(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6f}"
    return v


def write_run_outputs(run_results_dir: Path, metrics: dict[str, Any], pred: dict[str, Any], classes: Sequence[str],
                      meta: dict[str, Any]) -> None:
    run_results_dir.mkdir(parents=True, exist_ok=True)
    # Eğriler metrics.json'a yazılmaz; <model_key>_no_optuna.json içinde tutulur.
    write_json(run_results_dir / "metrics.json",
               {**meta, **{k: v for k, v in metrics.items() if k not in ("per_class", "curves")},
                "per_class": metrics["per_class"]})
    with open(run_results_dir / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PER_CLASS_CSV_COLUMNS)
        w.writeheader()
        for row in metrics["per_class"]:
            w.writerow({k: _csv_value(row.get(k)) for k in PER_CLASS_CSV_COLUMNS})
    with open(run_results_dir / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", *classes])
        for c, row in zip(classes, metrics["confusion_matrix"]):
            w.writerow([c, *row])
    with open(run_results_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "true_label", "true_class", "pred_label", "pred_class", *[f"prob_{c}" for c in classes]])
        for rp, yt, yp, pr in zip(pred["rel_paths"], pred["y_true"].tolist(), pred["y_pred"].tolist(), pred["probs"]):
            w.writerow([rp, yt, classes[yt], yp, classes[yp], *[f"{p:.6f}" for p in pr]])


# ---------------------------------------------------------------------------
# results/runs.csv (run_id'ye göre güncelleme, çoğaltma yok)
# ---------------------------------------------------------------------------


def read_runs_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and tuple(reader.fieldnames) != RUNS_CSV_COLUMNS:
            raise RuntimeError(f"{path} sütunları ortak şemadan farklı:\n  dosya: {reader.fieldnames}\n  şema : {list(RUNS_CSV_COLUMNS)}")
        return list(reader)


def upsert_runs_csv(path: Path, rows: Sequence[dict[str, Any]]) -> int:
    existing = read_runs_csv(path)
    by_id = {r["run_id"]: r for r in existing}
    for row in rows:
        missing = [c for c in RUNS_CSV_COLUMNS if c not in row or row[c] is None or row[c] == ""]
        if missing:
            raise RuntimeError(f"runs.csv satırında boş hücre: {row.get('run_id')} -> {missing}")
        by_id[row["run_id"]] = {c: _fmt(row[c]) for c in RUNS_CSV_COLUMNS}
    ordered = sorted(by_id.values(), key=lambda r: (r["arm"], int(r["seed"]), r["run_id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_CSV_COLUMNS)
        w.writeheader()
        w.writerows(ordered)
    return len(ordered)


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:.10g}"
    return str(v)


# ---------------------------------------------------------------------------
# results/summary.csv
# ---------------------------------------------------------------------------


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def build_summary_rows(runs: Sequence[dict[str, str]], arms: Sequence[str]) -> list[dict[str, Any]]:
    """Kol başına test macro-F1 / accuracy (ort ± std, ddof=1) ve processed − original farkı (tohum eşleştirilmiş).

    Not: tek kat (fold) varsayılır; satırlar tohuma göre gruplanır.
    """
    rows: list[dict[str, Any]] = []
    per_arm: dict[str, dict[int, dict[str, str]]] = {}
    for r in runs:
        per_arm.setdefault(r["arm"], {})[int(r["seed"])] = r
    for arm in arms:
        rs = per_arm.get(arm, {})
        seeds = sorted(rs)
        f1 = _mean_std([float(rs[s]["test_macro_f1"]) for s in seeds])
        acc = _mean_std([float(rs[s]["test_accuracy"]) for s in seeds])
        rows.append({"arm": arm, "n_runs": len(seeds), "seeds": " ".join(map(str, seeds)),
                     "test_macro_f1_mean": f1[0], "test_macro_f1_std": f1[1],
                     "test_accuracy_mean": acc[0], "test_accuracy_std": acc[1]})
    if "original" in per_arm and "processed" in per_arm:
        paired = sorted(set(per_arm["original"]) & set(per_arm["processed"]))
        d_f1 = _mean_std([float(per_arm["processed"][s]["test_macro_f1"]) - float(per_arm["original"][s]["test_macro_f1"]) for s in paired])
        d_acc = _mean_std([float(per_arm["processed"][s]["test_accuracy"]) - float(per_arm["original"][s]["test_accuracy"]) for s in paired])
        rows.append({"arm": DIFF_ROW_NAME, "n_runs": len(paired), "seeds": " ".join(map(str, paired)),
                     "test_macro_f1_mean": d_f1[0], "test_macro_f1_std": d_f1[1],
                     "test_accuracy_mean": d_acc[0], "test_accuracy_std": d_acc[1]})
    return rows


def write_summary_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r[c]) for c in SUMMARY_CSV_COLUMNS})
