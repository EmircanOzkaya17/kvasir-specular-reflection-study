"""Eğitim motoru: optimizer/çizelge, bir epoch eğitim, doğrulama, erken durdurma, checkpoint, çalışma döngüsü.

Bütün hiperparametreler config.yaml'dan gelir (aşama 2'de aranan değerler src.config.override_train ile
train bloğunun yerine geçer). Test bölümü bu modülde hiç kullanılmaz.
Kararsızlıkta (sonlu olmayan kayıp) hiçbir ayar kendiliğinden değiştirilmez; TrainingUnstable fırlatılır.
Bellek yetmezliği (torch.cuda.OutOfMemoryError) çağırana (scripts/tune.py) olduğu gibi bırakılır.

run_training isteğe bağlı iki argüman alır (varsayılanlarla davranış aşama 1 ile aynıdır):
  * epoch_callback(epoch, metrics): her epoch'un doğrulamasından, log satırından ve checkpoint kaydından
    sonra çağrılır; metrics = evaluate() çıktısı (val_macro_f1, val_loss, ...) + train_loss + lr.
    Ör. Optuna trial.report + budama. İçinden fırlatılan istisna (ör. optuna.TrialPruned)
    yukarı iletilir; önce DataLoader işçileri kapatılır ve GPU belleği boşaltılır.
  * save_checkpoints: False -> best.pt / last.pt yazılmaz, geri yükleme kontrolü atlanır (arama denemeleri);
    True -> ikisi de yazılır; None -> config'deki output.save_best / output.save_last.
run_summary.json tepe CUDA belleğini ve AdamW parametre grubu sayılarını (weight decay'li / weight decay 0) içerir.
"""

from __future__ import annotations

import csv
import gc
import math
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .config import Config, write_resolved_config
from .data import SplitScan, build_dataset, build_loader
from .metrics import MeanMeter, chance_level_macro_f1, compute_classification_metrics
from .model import build_model, param_groups_for_weight_decay
from .utils import now_iso, set_seed, write_json

TRAIN_LOG_FILENAME = "train_log.csv"
BEST_CKPT_FILENAME = "best.pt"
LAST_CKPT_FILENAME = "last.pt"
RUN_SUMMARY_FILENAME = "run_summary.json"
RUN_FAILED_FILENAME = "run_failed.json"
TRAIN_LOG_COLUMNS = ("epoch", "lr", "base_lr", "train_loss", "val_loss", "val_macro_f1", "val_accuracy", "epoch_seconds")
SELECTION_METRIC = "val_macro_f1"  # best.pt her zaman doğrulama macro-F1'e göre seçilir


class TrainingUnstable(RuntimeError):
    """Sonlu olmayan kayıp. Ayar değiştirme kararı kullanıcıya aittir."""


# ---------------------------------------------------------------------------
# Optimizer ve çizelge
# ---------------------------------------------------------------------------


def build_optimizer(cfg: Config, model: nn.Module) -> torch.optim.Optimizer:
    t = cfg.train
    groups = param_groups_for_weight_decay(model, t.weight_decay, t.wd_exclude_bias_norm)
    if t.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=t.lr)
    if t.optimizer == "adam":
        return torch.optim.Adam(groups, lr=t.lr)
    if t.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=t.lr, momentum=0.9, nesterov=True)
    raise ValueError(f"Desteklenmeyen train.optimizer: {t.optimizer!r}")


def build_scheduler(cfg: Config, optimizer: torch.optim.Optimizer, steps_per_epoch: int, epochs: int) -> LambdaLR:
    """Adım bazlı çizelge: doğrusal ısınma (0 -> lr, warmup_epochs boyunca) + kosinüs (lr -> 0).

    scheduler: none -> ısınma sonrası sabit. Toplam adım sayısı ısınmadan kısaysa (smoke) ısınma
    toplam adıma kırpılır.
    """
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = min(cfg.train.warmup_epochs * steps_per_epoch, total_steps)
    kind = cfg.train.scheduler

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if kind == "none":
            return 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Epoch döngüleri
# ---------------------------------------------------------------------------


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, scheduler: LambdaLR,
                    device: torch.device, amp_dtype: torch.dtype | None, cfg: Config,
                    max_batches: int | None = None, epoch: int = 0) -> dict[str, Any]:
    model.train()
    meter = MeanMeter()
    use_amp = amp_dtype is not None
    clip = cfg.train.grad_clip_norm
    steps = 0
    grad_norm_meter = MeanMeter()
    for step, (x, y, _idx) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y, label_smoothing=cfg.train.label_smoothing)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise TrainingUnstable(
                f"epoch {epoch}, adım {step}: kayıp sonlu değil ({loss_value}). "
                "Batch boyutu, çözünürlük veya öğrenme oranı kendiliğinden değiştirilmedi; karar kullanıcıya ait."
            )
        loss.backward()
        if clip is not None:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            grad_norm_meter.update(float(gn), 1)
        optimizer.step()
        scheduler.step()
        meter.update(loss_value, x.size(0))
        steps += 1
    if steps == 0:
        raise RuntimeError("Eğitim yükleyicisi hiç batch vermedi")
    return {"train_loss": meter.mean, "steps": steps, "samples": meter.count,
            "grad_norm_mean": grad_norm_meter.mean if clip is not None else None}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype | None,
             num_classes: int, max_batches: int | None = None) -> dict[str, Any]:
    """Doğrulama: kayıp (düz çapraz entropi, smoothing yok) + sınıflandırma metrikleri."""
    model.eval()
    meter = MeanMeter()
    use_amp = amp_dtype is not None
    y_true: list[int] = []
    y_pred: list[int] = []
    for step, (x, y, _idx) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y)
        meter.update(loss.item(), x.size(0))
        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.float().argmax(dim=1).cpu().tolist())
    metrics = compute_classification_metrics(y_true, y_pred, num_classes)
    return {"val_loss": meter.mean, "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"],
            "per_class_f1": metrics["per_class_f1"], "confusion_matrix": metrics["confusion_matrix"], "n": metrics["n"]}


# ---------------------------------------------------------------------------
# Erken durdurma
# ---------------------------------------------------------------------------


class EarlyStopping:
    """patience epoch boyunca iyileşme yoksa durdurur. patience=0 -> kapalı."""

    def __init__(self, metric: str, patience: int) -> None:
        if metric not in ("val_macro_f1", "val_loss", "val_acc"):
            raise ValueError(f"Bilinmeyen erken durdurma metriği: {metric!r}")
        self.metric = metric
        self.key = "val_accuracy" if metric == "val_acc" else metric
        self.mode = "min" if metric == "val_loss" else "max"
        self.patience = patience
        self.best: float | None = None
        self.bad_epochs = 0

    def step(self, val_metrics: dict[str, Any]) -> bool:
        """True -> dur."""
        value = float(val_metrics[self.key])
        improved = self.best is None or (value > self.best if self.mode == "max" else value < self.best)
        if improved:
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.patience > 0 and self.bad_epochs >= self.patience


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler: LambdaLR,
                    epoch: int, val_metrics: dict[str, Any], cfg: Config, arm: str, seed: int,
                    label_map: dict[str, int]) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "val_metrics": {k: v for k, v in val_metrics.items() if k != "confusion_matrix"},
        "timm_id": cfg.model.timm_id,
        "model_key": cfg.model.key,
        "arm": arm,
        "seed": seed,
        "label_map": label_map,
        "common_config_hash": cfg.common_config_hash,
        "saved_at": now_iso(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, model: nn.Module, device: torch.device, cfg: Config) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("timm_id") != cfg.model.timm_id:
        raise RuntimeError(f"{path}: checkpoint {ckpt.get('timm_id')!r} için, config {cfg.model.timm_id!r}")
    if ckpt.get("common_config_hash") != cfg.common_config_hash:
        raise RuntimeError(f"{path}: common_config_hash farklı (checkpoint {ckpt.get('common_config_hash')}, config {cfg.common_config_hash})")
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt


# ---------------------------------------------------------------------------
# Tek çalışma
# ---------------------------------------------------------------------------


def shutdown_loader_workers(loader: DataLoader | None) -> None:
    """Kalıcı (persistent) DataLoader işçilerini hemen kapatır; çöp toplayıcıyı beklemez."""
    if loader is None:
        return
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()
    if hasattr(loader, "_iterator"):
        loader._iterator = None


def run_training(cfg: Config, arm: str, seed: int, label_map: dict[str, int], train_scan: SplitScan,
                 val_scan: SplitScan, run_dir: Path, device: torch.device, amp_dtype: torch.dtype | None,
                 log, *, epochs: int, max_train_batches: int | None = None, max_val_batches: int | None = None,
                 step_name: str = "train",
                 epoch_callback: Callable[[int, dict[str, Any]], None] | None = None,
                 save_checkpoints: bool | None = None) -> dict[str, Any]:
    """Bir kol x bir tohum için tam eğitim döngüsü. run_dir içine bütün dosyaları yazar.

    epoch_callback ve save_checkpoints için modül açıklamasına bakın. İstisna (callback'ten, kararsızlıktan
    veya bellek yetmezliğinden) yukarı iletilmeden önce finally bloğu DataLoader işçilerini kapatır, model ve
    optimizer başvurularını bırakır ve CUDA önbelleğini boşaltır.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(label_map)
    save_best = cfg.output.save_best if save_checkpoints is None else bool(save_checkpoints)
    save_last = cfg.output.save_last if save_checkpoints is None else bool(save_checkpoints)
    set_seed(seed, cfg.runtime.deterministic)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    write_resolved_config(cfg, run_dir, {"step": step_name, "arm": arm, "seed": seed, "epochs": epochs,
                                         "max_train_batches": max_train_batches, "max_val_batches": max_val_batches,
                                         "save_best": save_best, "save_last": save_last})

    train_ds = build_dataset(cfg, arm, "train", label_map, train=True, scan=train_scan)
    val_ds = build_dataset(cfg, arm, "val", label_map, train=False, scan=val_scan)
    train_loader: DataLoader | None = build_loader(cfg, train_ds, train=True, seed=seed, device=device)
    val_loader: DataLoader | None = build_loader(cfg, val_ds, train=False, seed=seed, device=device)
    model: nn.Module | None = None
    optimizer: torch.optim.Optimizer | None = None
    scheduler: LambdaLR | None = None
    fresh: nn.Module | None = None

    log_path = run_dir / TRAIN_LOG_FILENAME
    best_path = run_dir / BEST_CKPT_FILENAME
    last_path = run_dir / LAST_CKPT_FILENAME
    best_f1 = -1.0
    best_epoch = 0
    best_val: dict[str, Any] | None = None
    early_stopped = False
    history: list[dict[str, Any]] = []
    restore: dict[str, Any] = {"checked": False}
    t_run = time.perf_counter()

    try:
        steps_per_epoch = len(train_loader) if max_train_batches is None else min(len(train_loader), max_train_batches)
        model = build_model(cfg, num_classes).to(device)
        optimizer = build_optimizer(cfg, model)
        n_params_decay = sum(p.numel() for p in optimizer.param_groups[0]["params"])
        n_params_no_decay = sum(p.numel() for g in optimizer.param_groups[1:] for p in g["params"])
        scheduler = build_scheduler(cfg, optimizer, steps_per_epoch, epochs)
        stopper = EarlyStopping(cfg.train.early_stopping.metric, cfg.train.early_stopping.patience)

        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=TRAIN_LOG_COLUMNS)
            writer.writeheader()
            for epoch in range(1, epochs + 1):
                t0 = time.perf_counter()
                tr = train_one_epoch(model, train_loader, optimizer, scheduler, device, amp_dtype, cfg,
                                     max_batches=max_train_batches, epoch=epoch)
                va = evaluate(model, val_loader, device, amp_dtype, num_classes, max_batches=max_val_batches)
                lr_now = optimizer.param_groups[0]["lr"]
                row = {"epoch": epoch, "lr": f"{lr_now:.8g}", "base_lr": f"{cfg.train.lr:.8g}",
                       "train_loss": f"{tr['train_loss']:.6f}", "val_loss": f"{va['val_loss']:.6f}",
                       "val_macro_f1": f"{va['val_macro_f1']:.6f}", "val_accuracy": f"{va['val_accuracy']:.6f}",
                       "epoch_seconds": f"{time.perf_counter() - t0:.1f}"}
                writer.writerow(row)
                f.flush()
                history.append({"epoch": epoch, "lr": lr_now, "train_loss": tr["train_loss"],
                                "val_loss": va["val_loss"], "val_macro_f1": va["val_macro_f1"],
                                "val_accuracy": va["val_accuracy"], "grad_norm_mean": tr["grad_norm_mean"],
                                "epoch_seconds": time.perf_counter() - t0})
                log.info("[%s/%s seed%d] epoch %3d/%d | lr %.3g | train %.4f | val %.4f | mF1 %.4f | acc %.4f | %.1fs",
                         step_name, arm, seed, epoch, epochs, lr_now, tr["train_loss"], va["val_loss"],
                         va["val_macro_f1"], va["val_accuracy"], time.perf_counter() - t0)

                if va[SELECTION_METRIC] > best_f1:
                    best_f1, best_epoch, best_val = va[SELECTION_METRIC], epoch, va
                    if save_best:
                        save_checkpoint(best_path, model, optimizer, scheduler, epoch, va, cfg, arm, seed, label_map)
                if save_last:
                    save_checkpoint(last_path, model, optimizer, scheduler, epoch, va, cfg, arm, seed, label_map)
                if epoch_callback is not None:
                    # doğrulama metrikleri + o epoch'un eğitim kaybı ve anlık lr; istisna yukarı iletilir,
                    # temizlik finally bloğunda
                    epoch_callback(epoch, {**va, "train_loss": tr["train_loss"], "lr": lr_now})
                if stopper.step(va):
                    early_stopped = True
                    log.info("[%s/%s seed%d] erken durdurma: %s %d epoch iyileşmedi (epoch %d)",
                             step_name, arm, seed, cfg.train.early_stopping.metric, stopper.bad_epochs, epoch)
                    break

        peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if device.type == "cuda" else None

        # --- best.pt'yi geri yükle, aynı doğrulama skorunu veriyor mu? ------------------------
        if save_best and best_path.exists():
            # Eğitilen modeli ve optimizer durumlarını serbest bırak; boş iskelet + best.pt için ek bellek gerekmesin.
            model = optimizer = scheduler = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            fresh = build_model(cfg, num_classes, pretrained=False).to(device)
            ckpt = load_checkpoint(best_path, fresh, device, cfg)
            re_val = evaluate(fresh, val_loader, device, amp_dtype, num_classes, max_batches=max_val_batches)
            restore = {
                "checked": True,
                "checkpoint_epoch": ckpt["epoch"],
                "val_macro_f1_at_save": best_f1,
                "val_macro_f1_restored": re_val["val_macro_f1"],
                "val_loss_at_save": best_val["val_loss"] if best_val else None,
                "val_loss_restored": re_val["val_loss"],
                "match": math.isclose(best_f1, re_val["val_macro_f1"], abs_tol=1e-6)
                and (best_val is None or math.isclose(best_val["val_loss"], re_val["val_loss"], rel_tol=1e-4, abs_tol=1e-5)),
            }
            del ckpt
        elif not save_best:
            restore = {"checked": False, "skipped": "checkpoint kaydı kapalı (save_checkpoints=False veya save_best=false)"}
    finally:
        # İşçi süreçlerini kapat, model/optimizer başvurularını bırak, CUDA önbelleğini boşalt.
        # Normal bitişte de, istisnada da (ör. optuna.TrialPruned, TrainingUnstable, OutOfMemoryError) çalışır.
        model = optimizer = scheduler = fresh = None
        shutdown_loader_workers(train_loader)
        shutdown_loader_workers(val_loader)
        train_loader = val_loader = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    chance = chance_level_macro_f1(num_classes)
    flags: list[str] = []
    if best_f1 <= chance * 1.5:
        flags.append(f"val_macro_f1 şans düzeyine yakın (best {best_f1:.4f}, şans ~{chance:.4f})")
    if restore.get("checked") and not restore.get("match"):
        flags.append("geri yüklenen best.pt aynı doğrulama skorunu vermedi")

    resolved = cfg.to_resolved_dict()
    summary = {
        "status": "completed",
        "step": step_name,
        "model_key": cfg.model.key,
        "timm_id": cfg.model.timm_id,
        "arm": arm,
        "seed": seed,
        "fold_id": cfg.data.fold_id,
        "num_classes": num_classes,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "steps_per_epoch": steps_per_epoch,
        "hyperparameters": {**resolved["train"], "input": resolved["input"], "augment": resolved["augment"]},
        "train_overrides": dict(cfg.train_overrides),
        "param_groups": {"weight_decay": n_params_decay, "no_weight_decay": n_params_no_decay},
        "epochs_requested": epochs,
        "epochs_run": len(history),
        "early_stopped": early_stopped,
        "best_epoch": best_epoch,
        "val_macro_f1": best_f1,
        "val_accuracy_at_best": best_val["val_accuracy"] if best_val else None,
        "val_loss_at_best": best_val["val_loss"] if best_val else None,
        "per_class_f1_at_best": best_val["per_class_f1"] if best_val else None,
        "confusion_matrix_at_best": best_val["confusion_matrix"] if best_val else None,
        "last_epoch_val_macro_f1": history[-1]["val_macro_f1"] if history else None,
        "restore_check": restore,
        "flags": flags,
        "common_config_hash": cfg.common_config_hash,
        "search_settings_hash": cfg.search_settings_hash,
        "run_dir": str(run_dir),
        "checkpoints_saved": {"best": save_best, "last": save_last},
        "files": {"train_log": str(log_path),
                  "best": str(best_path) if save_best and best_path.exists() else None,
                  "last": str(last_path) if save_last and last_path.exists() else None},
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype else None,
        "cuda_max_memory_allocated_gb": peak_gb,
        "total_seconds": round(time.perf_counter() - t_run, 1),
        "finished_at": now_iso(),
    }
    write_json(run_dir / RUN_SUMMARY_FILENAME, summary)
    return summary
