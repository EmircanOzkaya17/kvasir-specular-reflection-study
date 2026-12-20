"""Model başına test raporu: <model_key>_no_optuna.json ve model başına grafikler.

scripts/test.py, bütün checkpoint'ler test edildikten sonra bu modülü çağırır:

  * <proje kökü>/<model_key>_no_optuna.json
      Bu modelin optuna'sız (sabit hiperparametre) test sonuçlarının tamamı: tohum başına skaler metrikler,
      sınıf başına metrikler, karışıklık matrisleri, ROC/PR eğrileri (ortak ızgarada), güvenilirlik kutuları,
      eğitim geçmişi (train_log.csv), tahminler ve olasılıklar, veri parmak izleri. Model klasörlerinin
      dışındaki karşılaştırma betiği yalnızca bu dosyaları okur.
  * results/figures/<kol>/*.png  — modelin kendi test görselleri.
  * results/test_metrics_summary.csv — kol ve metrik başına ort ± std, min, maks.

Bu dosya üç model klasöründe birebir aynıdır (aynı grafikler, aynı dosya adları, aynı şema).
Test sonucuna bakılarak hiçbir ayar değiştirilmez.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # ekransız ortam (Colab / sunucu); grafikler yalnızca dosyaya yazılır
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from .evaluate import CALIBRATION_BINS, CURVE_GRID_POINTS, curve_grid  # noqa: E402
from .utils import to_jsonable  # noqa: E402

NO_OPTUNA_SCHEMA = "kvasir_no_optuna_results/v1"
NO_OPTUNA_SUFFIX = "_no_optuna.json"
FIGURES_DIRNAME = "figures"
METRIC_SUMMARY_FILENAME = "test_metrics_summary.csv"
PROB_DECIMALS = 6
FIG_DPI = 150

SCALAR_METRICS = ("macro_f1", "accuracy", "balanced_accuracy", "mcc", "macro_auc_ovr", "macro_average_precision",
                  "log_loss", "brier", "ece")
LOWER_IS_BETTER = ("log_loss", "brier", "ece")
METRIC_LABELS = {
    "macro_f1": "Macro-F1", "accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.", "mcc": "MCC",
    "macro_auc_ovr": "Macro ROC-AUC", "macro_average_precision": "Macro AP", "log_loss": "Log loss",
    "brier": "Brier", "ece": "ECE",
}
PER_CLASS_KEYS = ("precision", "recall", "f1", "auc", "average_precision")

# Grafik paleti (açık tema). Kategorik renkler sabit sırayla atanır, döngüye sokulmaz.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SEQ_BLUE = ("#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
_SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)

_STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8, "text.color": INK, "font.size": 9,
    "lines.linewidth": 1.4, "lines.solid_capstyle": "round",
    "figure.titlesize": 11, "figure.titleweight": "bold",
}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------


def no_optuna_filename(model_key: str) -> str:
    return f"{model_key}{NO_OPTUNA_SUFFIX}"


def split_fingerprint(samples: Sequence[Any]) -> str:
    """Göreli yol + etiket listesinin SHA-256 özeti (modeller aynı bölmeyi mi kullanıyor?)."""
    h = hashlib.sha256()
    for s in samples:
        h.update(f"{s.rel_path}\t{s.label}\n".encode("utf-8"))
    return h.hexdigest()


def read_train_log(path: Path) -> list[dict[str, Any]]:
    """engine.py'nin yazdığı train_log.csv -> sayısal satırlar (dosya yoksa boş liste)."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: (int(v) if k == "epoch" else float(v)) for k, v in r.items() if v not in (None, "")})
    return rows


def summarize(values: Sequence[float | None]) -> dict[str, Any]:
    """Tohumlar üzerinden ort, örneklem std (ddof=1), min, maks; None değerler atlanır."""
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not v:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {"mean": statistics.fmean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0,
            "min": min(v), "max": max(v), "n": len(v)}


def _clean(obj: Any) -> Any:
    """NaN / sonsuz -> None (geçerli JSON)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def _json_pretty(obj: Any, level: int = 0) -> str:
    """Girintili JSON; yalnızca skaler içeren listeler tek satırda (olasılık satırları okunur kalır)."""
    pad, pad1 = "  " * level, "  " * (level + 1)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{pad1}{json.dumps(str(k), ensure_ascii=False)}: {_json_pretty(v, level + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if all(not isinstance(v, (dict, list)) for v in obj):
            return "[" + ", ".join(json.dumps(v, ensure_ascii=False, allow_nan=False) for v in obj) + "]"
        return "[\n" + ",\n".join(pad1 + _json_pretty(v, level + 1) for v in obj) + "\n" + pad + "]"
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


# ---------------------------------------------------------------------------
# <model_key>_no_optuna.json
# ---------------------------------------------------------------------------


def build_run_record(*, seed: int, run_id: str, run_summary: dict[str, Any], checkpoint_epoch: Any,
                     metrics: dict[str, Any], pred: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    """Bir (kol, tohum) çalışmasının test kaydı."""
    probs = np.round(np.asarray(pred["probs"], dtype=np.float64), PROB_DECIMALS)
    return {
        "seed": seed,
        "run_id": run_id,
        "best_epoch": run_summary.get("best_epoch"),
        "checkpoint_epoch": checkpoint_epoch,
        "epochs_run": run_summary.get("epochs_run"),
        "early_stopped": run_summary.get("early_stopped"),
        "train_seconds": run_summary.get("total_seconds"),
        "cuda_max_memory_allocated_gb": run_summary.get("cuda_max_memory_allocated_gb"),
        "val_macro_f1": run_summary.get("val_macro_f1"),
        "val_accuracy_at_best": run_summary.get("val_accuracy_at_best"),
        "flags": run_summary.get("flags", []),
        "metrics": {m: metrics.get(m) for m in SCALAR_METRICS},
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "curves": metrics.get("curves"),
        "history": history,
        "y_pred": np.asarray(pred["y_pred"]).astype(int).tolist(),
        "probs": probs.tolist(),
    }


def build_arm_block(*, classes: Sequence[str], test_split_dir: Path, rel_paths: Sequence[str],
                    y_true: Sequence[int], fingerprints: dict[str, str],
                    runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Bir kolun bütün tohumları: önce özetler, sonra büyük diziler (dosya üstten okunur kalsın)."""
    runs = sorted(runs, key=lambda r: r["seed"])
    per_class_summary = []
    for i, c in enumerate(classes):
        row: dict[str, Any] = {"class": c, "idx": i, "support": runs[0]["per_class"][i]["support"]}
        for k in PER_CLASS_KEYS:
            row[k] = summarize([r["per_class"][i].get(k) for r in runs])
        per_class_summary.append(row)
    return {
        "n_runs": len(runs),
        "seeds": [r["seed"] for r in runs],
        "n_test": len(y_true),
        "test_split_dir": str(test_split_dir),
        "fingerprints": dict(fingerprints),
        "summary": {m: summarize([r["metrics"].get(m) for r in runs]) for m in SCALAR_METRICS},
        "per_class_summary": per_class_summary,
        "training_summary": {k: summarize([r.get(k) for r in runs])
                             for k in ("val_macro_f1", "best_epoch", "epochs_run", "train_seconds")},
        "rel_paths": list(rel_paths),
        "y_true": [int(v) for v in y_true],
        "runs": list(runs),
    }


def build_no_optuna_payload(*, model_key: str, timm_id: str, n_params: int | None, fold_id: int,
                            common_config_hash: str, classes: Sequence[str], hyperparameters: dict[str, Any],
                            arms: dict[str, dict[str, Any]], missing_runs: Sequence[dict[str, str]],
                            environment: dict[str, Any], created_at: str) -> dict[str, Any]:
    return {
        "schema": NO_OPTUNA_SCHEMA,
        "stage": "no_optuna (sabit hiperparametre, config.yaml)",
        "created_at": created_at,
        "model_key": model_key,
        "timm_id": timm_id,
        "n_params": n_params,
        "fold_id": fold_id,
        "common_config_hash": common_config_hash,
        "classes": list(classes),
        "num_classes": len(classes),
        "primary_metric": "macro_f1",
        "metrics_lower_is_better": list(LOWER_IS_BETTER),
        "curve_grid": np.round(curve_grid(CURVE_GRID_POINTS), 6).tolist(),
        "calibration_bins": CALIBRATION_BINS,
        "hyperparameters": hyperparameters,
        "environment": environment,
        "missing_runs": list(missing_runs),
        "arms": arms,
    }


def write_no_optuna(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _json_pretty(_clean(to_jsonable(payload)))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def write_metric_summary_csv(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model_key", "arm", "metric", "mean", "std", "min", "max", "n_runs", "lower_is_better"])
        for arm, block in payload["arms"].items():
            for m in SCALAR_METRICS:
                s = block["summary"][m]
                w.writerow([payload["model_key"], arm, m, *[("" if s[k] is None else f"{s[k]:.6f}")
                                                            for k in ("mean", "std", "min", "max")],
                            s["n"], str(m in LOWER_IS_BETTER).lower()])
    return path


# ---------------------------------------------------------------------------
# Model başına grafikler
# ---------------------------------------------------------------------------


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _ms(s: dict[str, Any]) -> str:
    if s.get("mean") is None:
        return "tanımsız"
    if s.get("n") == 1:  # tek eğitim: std ölçülemez, "± 0.000" yanıltıcı olur
        return f"{s['mean']:.3f}"
    return f"{s['mean']:.3f} ± {s['std']:.3f}"


def _fig_seed_metrics(block: dict[str, Any], title: str, path: Path) -> Path:
    upper = ["macro_f1", "accuracy", "balanced_accuracy", "mcc", "macro_auc_ovr", "macro_average_precision"]
    lower = ["ece", "brier"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [3, 2]})
    for ax, metrics, sub in ((axes[0], upper, "Yüksek daha iyi"), (axes[1], lower, "Düşük daha iyi")):
        ys = np.arange(len(metrics))[::-1]
        all_vals: list[float] = []
        for y, m in zip(ys, metrics):
            vals = [r["metrics"][m] for r in block["runs"] if r["metrics"].get(m) is not None]
            if not vals:
                continue
            all_vals += vals
            s = block["summary"][m]
            ax.scatter(vals, [y] * len(vals), s=22, color=MUTED, alpha=0.85, linewidths=0, zorder=2)
            ax.errorbar(s["mean"], y, xerr=s["std"], fmt="o", color=SERIES[0], ms=7, capsize=3, lw=1.4,
                        mec=SURFACE, mew=1.5, zorder=3)
            ax.annotate(_ms(s), (s["mean"], y), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=8, color=INK)
        if all_vals:
            lo, hi = min(all_vals), max(all_vals)
            pad = max(0.01, 0.25 * (hi - lo))
            floor = -1.02 if lo < 0 else -0.02  # MCC negatif olabilir; diğerleri >= 0
            ceil = 1.02 if sub == "Yüksek daha iyi" else hi + pad
            ax.set_xlim(max(floor, lo - pad), min(ceil, hi + pad))
        ax.set_yticks(ys, [METRIC_LABELS[m] for m in metrics])
        ax.set_ylim(-0.7, len(metrics) - 0.2)
        ax.grid(axis="y", visible=False)
        ax.set_title(sub, loc="left")
    handles = [Line2D([], [], ls="", marker="o", color=MUTED, ms=5, label="tohum"),
               Line2D([], [], ls="-", marker="o", color=SERIES[0], ms=6, label="ortalama ± std")]
    axes[1].legend(handles=handles, loc="lower right")
    fig.suptitle(f"{title}  |  log loss {_ms(block['summary']['log_loss'])}", x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path)


def _fig_confusion(block: dict[str, Any], classes: Sequence[str], title: str, path: Path) -> Path:
    cm = np.sum([np.asarray(r["confusion_matrix"], dtype=float) for r in block["runs"]], axis=0)
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
    k = len(classes)
    side = 0.6 * k + 2.2
    fig, ax = plt.subplots(figsize=(side + 1.6, side))
    im = ax.imshow(norm, cmap=_SEQ_CMAP, vmin=0.0, vmax=1.0)
    for i in range(k):
        for j in range(k):
            if cm[i, j] > 0:
                ax.text(j, i, f"{100 * norm[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if norm[i, j] > 0.55 else INK)
    support = rows[:, 0] / max(1, len(block["runs"]))
    ax.set_xticks(range(k), classes, rotation=35, ha="right")
    ax.set_yticks(range(k), [f"{c}  (n={int(round(s))})" for c, s in zip(classes, support)])
    ax.set_xticks(np.arange(k + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(k + 1) - 0.5, minor=True)
    ax.grid(False)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.outline.set_visible(False)
    cbar.set_label("Satır yüzdesi (gerçek sınıfın ne kadarı)")
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_title(f"{title}\nKarışıklık matrisi (%, satıra göre; {len(block['runs'])} tohum birleşik)", loc="left")
    return _save(fig, path)


def _fig_per_class(block: dict[str, Any], classes: Sequence[str], title: str, path: Path) -> Path:
    k = len(classes)
    parts = (("precision", "Precision"), ("recall", "Recall (duyarlılık)"), ("f1", "F1"))
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * k + 1.6))
    h = 0.26
    for mi, (key, label) in enumerate(parts):
        mean = [block["per_class_summary"][i][key]["mean"] or 0.0 for i in range(k)]
        std = [block["per_class_summary"][i][key]["std"] or 0.0 for i in range(k)]
        ax.barh(np.arange(k) + (mi - 1) * h, mean, height=h, color=SERIES[mi], edgecolor=SURFACE, linewidth=1.0,
                xerr=std, error_kw={"ecolor": INK_2, "elinewidth": 0.8, "capsize": 2}, label=label)
    ax.set_yticks(np.arange(k), classes)
    ax.invert_yaxis()
    lo = min(block["per_class_summary"][i][key]["min"] or 0.0 for i in range(k) for key, _ in parts)
    ax.set_xlim(max(0.0, min(0.9, lo) - 0.1), 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Değer (tohumlar üzerinden ortalama ± std)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3)
    ax.set_title(f"{title}\nSınıf başına precision / recall / F1", loc="left", pad=22)
    return _save(fig, path)


def _fig_curve_grid(block: dict[str, Any], classes: Sequence[str], grid: np.ndarray, kind: str, title: str,
                    path: Path) -> Path:
    roc = kind == "roc"
    key_pc = "roc_tpr_per_class" if roc else "pr_precision_per_class"
    key_macro = "roc_tpr_macro" if roc else "pr_precision_macro"
    metric_pc = "auc" if roc else "average_precision"
    metric_macro = "macro_auc_ovr" if roc else "macro_average_precision"
    label = "AUC" if roc else "AP"
    n_test = block["n_test"]
    panels = list(classes) + ["Macro ortalama"]
    ncols = 3
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.9 * nrows), sharex=True, sharey=True,
                             squeeze=False)
    runs = [r for r in block["runs"] if r.get("curves")]
    for pi, name in enumerate(panels):
        ax = axes.flat[pi]
        is_macro = pi == len(classes)
        if is_macro:
            curves = [r["curves"][key_macro] for r in runs if r["curves"][key_macro] is not None]
            s = block["summary"][metric_macro]
            prevalence = 1.0 / len(classes)
        else:
            curves = [r["curves"][key_pc][pi] for r in runs if r["curves"][key_pc][pi] is not None]
            s = block["per_class_summary"][pi][metric_pc]
            prevalence = block["per_class_summary"][pi]["support"] / max(1, n_test)
        if roc:
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8)
        else:
            ax.axhline(prevalence, color=MUTED, lw=0.8)
        if curves:
            arr = np.asarray(curves, dtype=float)
            color = INK if is_macro else SERIES[0]
            if len(curves) > 1:
                ax.fill_between(grid, arr.min(axis=0), arr.max(axis=0), color=color, alpha=0.15, linewidth=0)
            ax.plot(grid, arr.mean(axis=0), color=color, lw=1.6)
        ax.set_title(f"{name}\n{label} {_ms(s)}", fontsize=9, loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.supxlabel("Yanlış pozitif oranı (1 − özgüllük)" if roc else "Recall (duyarlılık)", fontsize=9, color=INK_2)
    fig.supylabel("Doğru pozitif oranı (duyarlılık)" if roc else "Precision", fontsize=9, color=INK_2)
    ref = "gri çizgi: rastgele sınıflandırıcı" if roc else "gri çizgi: sınıf oranı (rastgele sınıflandırıcı)"
    fig.suptitle(f"{title}\n{'ROC' if roc else 'Precision-Recall'} eğrileri, bire-karşı-hepsi "
                 f"(çizgi: tohum ortalaması, bant: min–maks; {ref})", x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path)


def _fig_calibration(block: dict[str, Any], title: str, path: Path) -> Path:
    rel = [r["curves"]["reliability"] for r in block["runs"] if r.get("curves")]
    count = np.sum([np.asarray(x["count"], dtype=float) for x in rel], axis=0)
    s_conf = np.sum([np.asarray(x["sum_confidence"], dtype=float) for x in rel], axis=0)
    s_corr = np.sum([np.asarray(x["sum_correct"], dtype=float) for x in rel], axis=0)
    n_bins = len(count)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mask = count > 0
    conf = np.divide(s_conf, count, out=np.zeros_like(s_conf), where=mask)
    acc = np.divide(s_corr, count, out=np.zeros_like(s_corr), where=mask)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot([0, 1], [0, 1], color=MUTED, lw=0.9, label="mükemmel kalibrasyon")
    ax1.plot(conf[mask], acc[mask], marker="o", ms=5, color=SERIES[0], lw=1.5, mec=SURFACE, mew=1.0,
             label="model (tohumlar birleşik)")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("Ortalama güven (en yüksek olasılık)")
    ax1.set_ylabel("Gerçek doğruluk")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=2)
    ax1.set_title(f"Güvenilirlik diyagramı  |  ECE {_ms(block['summary']['ece'])}", loc="left")
    ax2.bar(centers, count / max(1, len(rel)), width=1.0 / n_bins, color=SERIES[0], edgecolor=SURFACE, linewidth=1.0)
    ax2.set_xlim(0, 1)
    ax2.grid(axis="x", visible=False)
    ax2.set_xlabel("Güven (en yüksek olasılık)")
    ax2.set_ylabel("Görüntü sayısı (tohum başına ortalama)")
    ax2.set_title("Güven dağılımı", loc="left")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path)


def _fig_training(block: dict[str, Any], title: str, path: Path) -> Path | None:
    runs = [r for r in block["runs"] if r.get("history")]
    if not runs:
        return None
    panels = (("train_loss", "Eğitim kaybı (label smoothing dahil)"), ("val_loss", "Doğrulama kaybı"),
              ("val_macro_f1", "Doğrulama macro-F1"))
    max_ep = max(h["epoch"] for r in runs for h in r["history"])
    epochs = np.arange(1, max_ep + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for ax, (key, label) in zip(axes, panels):
        mat = np.full((len(runs), max_ep), np.nan)
        for ri, r in enumerate(runs):
            for h in r["history"]:
                if key in h:
                    mat[ri, h["epoch"] - 1] = h[key]
            ax.plot([h["epoch"] for h in r["history"]], [h.get(key, np.nan) for h in r["history"]],
                    color=INK_2, alpha=0.35, lw=0.9)
        has = ~np.all(np.isnan(mat), axis=0)
        ax.plot(epochs[has], np.nanmean(mat[:, has], axis=0), color=SERIES[0], lw=1.9)
        if key == "val_macro_f1":
            for r in runs:
                be = r.get("best_epoch")
                hv = {h["epoch"]: h.get(key) for h in r["history"]}
                if be in hv and hv[be] is not None:
                    ax.scatter([be], [hv[be]], s=28, color=SERIES[1], edgecolor=SURFACE, linewidth=1.0, zorder=3)
        ax.set_title(label, loc="left")
        ax.set_xlabel("Epoch")
    handles = [Line2D([], [], color=INK_2, alpha=0.5, lw=0.9, label="tek tohum"),
               Line2D([], [], color=SERIES[0], lw=1.9, label="ortalama (o epoch'a ulaşan tohumlar)"),
               Line2D([], [], ls="", marker="o", color=SERIES[1], ms=5, label="seçilen checkpoint (best.pt)")]
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.suptitle(title, x=0.01, y=0.99, ha="left")
    fig.legend(handles=handles, loc="upper left", ncol=3, bbox_to_anchor=(0.01, 0.93))
    return _save(fig, path)


def make_model_figures(payload: dict[str, Any], figures_root: Path) -> list[Path]:
    """results/figures/<kol>/ altına modelin test görsellerini yazar; yazılan dosyaları döndürür."""
    classes = payload["classes"]
    grid = np.asarray(payload["curve_grid"], dtype=float)
    written: list[Path] = []
    with plt.rc_context(_STYLE):
        for arm, block in payload["arms"].items():
            if not block["runs"]:
                continue
            out = figures_root / arm
            out.mkdir(parents=True, exist_ok=True)
            title = f"{payload['model_key']} ({payload['timm_id']}) · kol: {arm} · {block['n_runs']} tohum · n_test={block['n_test']}"
            written.append(_fig_seed_metrics(block, title, out / "01_test_metrikleri_tohum.png"))
            written.append(_fig_confusion(block, classes, title, out / "02_karisiklik_matrisi.png"))
            written.append(_fig_per_class(block, classes, title, out / "03_sinif_basina_metrikler.png"))
            written.append(_fig_curve_grid(block, classes, grid, "roc", title, out / "04_roc_egrileri.png"))
            written.append(_fig_curve_grid(block, classes, grid, "pr", title, out / "05_pr_egrileri.png"))
            written.append(_fig_calibration(block, title, out / "06_kalibrasyon.png"))
            tr = _fig_training(block, title, out / "07_egitim_egrileri.png")
            if tr is not None:
                written.append(tr)
    return written
