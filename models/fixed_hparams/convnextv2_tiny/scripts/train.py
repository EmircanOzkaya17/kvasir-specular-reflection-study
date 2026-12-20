"""Eğitim ve doğrulama:  python scripts/train.py --step smoke | train

smoke : her kol için smoke bloğundaki kısa ayarlarla deneme (veri yükleme, eğitim adımı, doğrulama,
        checkpoint kaydı, geri yükleyip aynı skoru üretme). Çıktı outputs/_smoke/<kol>/seed<tohum>/.
        outputs/_smoke/smoke_summary.json yazılır. smoke geçmeden train başlamaz.
train : data.arms x train.seeds için birer çalışma (outputs/fold<id>/<kol>/seed<tohum>/).
        run_summary.json bulunan çalışma yeniden başlatılmaz. Sonunda outputs/fold<id>/training_complete.json.

Test bölümü bu betikte hiç okunmaz. Bütün ayarlar config.yaml'dan gelir; komut satırı yalnızca adımı seçer.

Not: Windows'ta DataLoader işçileri (spawn) bu dosyayı yeniden içe aktarır. Ağır kütüphaneler (timm,
scikit-learn) bu yüzden modül düzeyinde değil, fonksiyon içinde içe aktarılır; işçiler yalnızca
src.data'nın ihtiyaç duyduğu torch/torchvision/PIL'i yükler.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if TYPE_CHECKING:  # yalnızca tip denetimi; çalışma zamanında içe aktarılmaz
    import torch

    from src.config import Config
    from src.data import SplitScan

SMOKE_DIRNAME = "_smoke"
SMOKE_SUMMARY_FILENAME = "smoke_summary.json"
TRAINING_COMPLETE_FILENAME = "training_complete.json"
TRAIN_SPLITS = ("train", "val")  # test burada yok


def prepare_data(cfg: Config, log) -> tuple[dict[str, int], dict[str, dict[str, SplitScan]]]:
    """Etiket eşlemesi (original/train) ve yalnızca train/val taramaları (iki kol)."""
    from src.data import LABEL_MAP_FILENAME, DataError, ensure_label_map, scan_split

    out_dir = cfg.output.output_root
    out_dir.mkdir(parents=True, exist_ok=True)
    label_map, created = ensure_label_map(cfg.data.split_dir("original", "train"), out_dir / LABEL_MAP_FILENAME)
    log.info("Etiket eşlemesi: %d sınıf (%s)", len(label_map), "yeni yazıldı" if created else "mevcut dosyayla aynı")
    scans: dict[str, dict[str, Any]] = {}
    for arm in cfg.data.arms:
        scans[arm] = {}
        for split in TRAIN_SPLITS:
            scan = scan_split(cfg.data.split_dir(arm, split), label_map)
            if scan.total == 0:
                raise DataError(f"{arm}/{split}: hiç görüntü yok ({scan.split_dir})")
            scans[arm][split] = scan
            log.info("%-9s %-5s %6d görüntü", arm, split, scan.total)
    if "original" in scans and "processed" in scans:
        for split in TRAIN_SPLITS:
            if scans["original"][split].rel_paths != scans["processed"][split].rel_paths:
                raise DataError(f"{split}: iki kolun dosya listeleri farklı; aynı tohum aynı örnek sırasını veremez. "
                                "Önce scripts/check_setup.py raporuna bakın.")
    return label_map, scans


def step_smoke(cfg: Config, device: torch.device, amp_dtype, log) -> int:
    from src.engine import run_training
    from src.utils import now_iso, write_json

    label_map, scans = prepare_data(cfg, log)
    smoke_root = cfg.output.output_root / SMOKE_DIRNAME
    seed = cfg.train.seeds[0]
    summary: dict[str, Any] = {"ok": False, "common_config_hash": cfg.common_config_hash, "seed": seed,
                               "smoke": {"epochs": cfg.smoke.epochs, "max_train_batches": cfg.smoke.max_train_batches,
                                         "max_val_batches": cfg.smoke.max_val_batches}, "arms": {}, "problems": []}
    for arm in cfg.data.arms:
        run_dir = smoke_root / arm / f"seed{seed}"
        log.info("=== smoke: %s -> %s", arm, run_dir)
        res = run_training(cfg, arm, seed, label_map, scans[arm]["train"], scans[arm]["val"], run_dir, device,
                           amp_dtype, log, epochs=cfg.smoke.epochs, max_train_batches=cfg.smoke.max_train_batches,
                           max_val_batches=cfg.smoke.max_val_batches, step_name="smoke")
        checks = {
            "epochs_run": res["epochs_run"] == cfg.smoke.epochs or res["early_stopped"],
            "train_log_exists": Path(res["files"]["train_log"]).exists(),
            "best_pt_exists": res["files"]["best"] is not None,
            "last_pt_exists": res["files"]["last"] is not None or not cfg.output.save_last,
            "restore_matches": bool(res["restore_check"].get("match")),
        }
        for name, ok in checks.items():
            if not ok:
                summary["problems"].append(f"{arm}: {name} başarısız")
        summary["arms"][arm] = {"run_dir": str(run_dir), "checks": checks, "epochs_run": res["epochs_run"],
                                "val_macro_f1": res["val_macro_f1"], "restore_check": res["restore_check"],
                                "lr_logged": res["hyperparameters"]["lr"], "flags": res["flags"],
                                "cuda_max_memory_allocated_gb": res["cuda_max_memory_allocated_gb"]}
    summary["ok"] = not summary["problems"]
    summary["finished_at"] = now_iso()
    path = smoke_root / SMOKE_SUMMARY_FILENAME
    write_json(path, summary)
    log.info("smoke %s -> %s", "GEÇTİ" if summary["ok"] else "BAŞARISIZ", path)
    for arm, a in summary["arms"].items():
        log.info("smoke %-9s mF1 %.4f | geri yükleme eşleşti: %s | lr %.3g | CUDA tepe bellek %s GB",
                 arm, a["val_macro_f1"], a["restore_check"].get("match"), a["lr_logged"],
                 a["cuda_max_memory_allocated_gb"])
    for p in summary["problems"]:
        log.error("smoke: %s", p)
    return 0 if summary["ok"] else 1


def require_smoke_passed(cfg: Config) -> None:
    from src.utils import RuntimeSetupError, read_json

    path = cfg.output.output_root / SMOKE_DIRNAME / SMOKE_SUMMARY_FILENAME
    if not path.exists():
        raise RuntimeSetupError(f"smoke geçmeden tam eğitim başlamaz: {path} yok. Önce: python scripts/train.py --step smoke")
    s = read_json(path)
    if not s.get("ok"):
        raise RuntimeSetupError(f"Son smoke başarısız ({path}); sorunları giderip smoke'u yeniden çalıştırın.")
    if s.get("common_config_hash") != cfg.common_config_hash:
        raise RuntimeSetupError(
            "config.yaml'ın ortak blokları son smoke'tan beri değişti "
            f"(smoke {s.get('common_config_hash')}, şimdi {cfg.common_config_hash}). smoke'u yeniden çalıştırın."
        )


def step_train(cfg: Config, device: torch.device, amp_dtype, log) -> int:
    import torch

    from src.engine import RUN_FAILED_FILENAME, RUN_SUMMARY_FILENAME, TrainingUnstable, run_training
    from src.utils import RuntimeSetupError, now_iso, read_json, write_json

    require_smoke_passed(cfg)
    label_map, scans = prepare_data(cfg, log)
    fold_dir = cfg.output.output_root / f"fold{cfg.data.fold_id}"
    planned = [(arm, seed) for arm in cfg.data.arms for seed in cfg.train.seeds]
    log.info("Planlanan çalışma: %d (%d kol x %d tohum)", len(planned), len(cfg.data.arms), len(cfg.train.seeds))

    summaries: list[dict[str, Any]] = []
    skipped = 0
    for i, (arm, seed) in enumerate(planned, 1):
        run_dir = cfg.run_dir(arm, seed)
        summary_path = run_dir / RUN_SUMMARY_FILENAME
        if summary_path.exists():
            s = read_json(summary_path)
            if s.get("common_config_hash") != cfg.common_config_hash:
                raise RuntimeSetupError(
                    f"{summary_path} farklı bir common_config_hash ile üretilmiş ({s.get('common_config_hash')}); "
                    "aynı fold klasöründe farklı ayarlar karışmamalı. Eski çıktıları bilinçli olarak taşıyın."
                )
            log.info("[%d/%d] %s seed%d: run_summary.json var, atlanıyor", i, len(planned), arm, seed)
            summaries.append(s)
            skipped += 1
            continue
        failed_path = run_dir / RUN_FAILED_FILENAME
        if failed_path.exists():
            failed_path.unlink()  # yeniden deneme: eski hata kaydı kaldırılır (veri değil, çıktı dosyası)
        log.info("=== [%d/%d] train: %s seed%d -> %s", i, len(planned), arm, seed, run_dir)
        try:
            s = run_training(cfg, arm, seed, label_map, scans[arm]["train"], scans[arm]["val"], run_dir, device,
                             amp_dtype, log, epochs=cfg.train.epochs, step_name="train")
        except (TrainingUnstable, torch.cuda.OutOfMemoryError) as e:
            info = {"status": "failed", "arm": arm, "seed": seed, "error_type": type(e).__name__, "message": str(e),
                    "common_config_hash": cfg.common_config_hash, "failed_at": now_iso()}
            write_json(failed_path, info)
            log.error("[%s seed%d] %s: %s", arm, seed, type(e).__name__, e)
            log.error("Hiçbir ayar kendiliğinden değiştirilmedi. Değişiklik kararı kullanıcıya ait; "
                      "düzeltme sonrası aynı komut kalan çalışmaları sürdürür.")
            return 1
        summaries.append(s)
        for flag in s["flags"]:
            log.warning("[%s seed%d] %s", arm, seed, flag)

    complete = {
        "fold_id": cfg.data.fold_id,
        "model_key": cfg.model.key,
        "timm_id": cfg.model.timm_id,
        "common_config_hash": cfg.common_config_hash,
        "runs_planned": len(planned),
        "runs_completed": len(summaries),
        "runs_skipped_existing": skipped,
        "per_arm": summarize_per_arm(summaries),
        "early_stopped_runs": [f"{s['arm']}/seed{s['seed']} (epoch {s['epochs_run']}, best {s['best_epoch']})"
                               for s in summaries if s.get("early_stopped")],
        "flagged_runs": {f"{s['arm']}/seed{s['seed']}": s["flags"] for s in summaries if s.get("flags")},
        "cuda_max_memory_allocated_gb_max": max((s.get("cuda_max_memory_allocated_gb") or 0.0) for s in summaries),
        "runs": [{k: s.get(k) for k in ("arm", "seed", "best_epoch", "epochs_run", "early_stopped", "val_macro_f1",
                                        "val_accuracy_at_best", "val_loss_at_best", "cuda_max_memory_allocated_gb",
                                        "run_dir", "total_seconds")}
                 for s in summaries],
        "finished_at": now_iso(),
    }
    path = fold_dir / TRAINING_COMPLETE_FILENAME
    write_json(path, complete)
    log.info("-" * 78)
    for arm, r in complete["per_arm"].items():
        log.info("%-9s val macro-F1: %.4f ± %.4f (n=%d) | acc %.4f", arm, r["mean_val_macro_f1"],
                 r["std_val_macro_f1"], r["n"], r["mean_val_accuracy"])
    log.info("Erken duran: %s", complete["early_stopped_runs"] or "yok")
    log.info("training_complete.json -> %s", path)
    return 0


def summarize_per_arm(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in sorted({s["arm"] for s in summaries}):
        rs = sorted((s for s in summaries if s["arm"] == arm), key=lambda s: s["seed"])
        f1s = [float(s["val_macro_f1"]) for s in rs]
        accs = [float(s["val_accuracy_at_best"]) for s in rs]
        out[arm] = {
            "n": len(rs),
            "seeds": [s["seed"] for s in rs],
            "val_macro_f1_per_seed": f1s,
            "mean_val_macro_f1": statistics.fmean(f1s),
            "std_val_macro_f1": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,  # örneklem std (ddof=1)
            "mean_val_accuracy": statistics.fmean(accs),
            "best_epochs": [s["best_epoch"] for s in rs],
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", required=True, choices=("smoke", "train"), help="çalıştırılacak adım")
    args = parser.parse_args()

    from src.config import ConfigError, load_config
    from src.data import DataError
    from src.model import ModelError
    from src.utils import RuntimeSetupError, resolve_amp_dtype, resolve_device, setup_logging

    log = setup_logging()
    try:
        cfg = load_config()
    except ConfigError as e:
        log.error("config.yaml yüklenemedi:\n%s", e)
        return 1
    log.info("config.yaml yüklendi | step=%s | common_config_hash=%s", args.step, cfg.common_config_hash)
    try:
        device = resolve_device(cfg.runtime.device)
        amp_dtype = resolve_amp_dtype(cfg.train.amp_dtype, device)  # bf16 desteklenmiyorsa hata, geri düşüş yok
        if args.step == "smoke":
            return step_smoke(cfg, device, amp_dtype, log)
        return step_train(cfg, device, amp_dtype, log)
    except (ConfigError, DataError, ModelError, RuntimeSetupError) as e:
        log.error("%s: %s", type(e).__name__, e)
        return 1
    except Exception:  # noqa: BLE001
        log.error("beklenmeyen hata:\n%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
