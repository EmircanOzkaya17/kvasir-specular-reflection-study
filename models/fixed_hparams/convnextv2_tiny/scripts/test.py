"""Test ve raporlama:  python scripts/test.py

Koruma: outputs/fold<id>/training_complete.json yoksa çalışmaz. Her çalışmanın best.pt dosyası yüklenir ve
model KENDİ kolunun test setinde bir kez değerlendirilir (original -> original test, processed -> processed test).
Dönüşüm yalnızca resize + normalizasyon. Test sonucuna bakılarak hiçbir ayar, checkpoint seçimi veya
hiperparametre değiştirilmez.

Çıktılar (dört projede ortak şema; bu dosya üç model klasöründe birebir aynıdır):
  <proje kökü>/<model_key>_no_optuna.json  modelin bütün test sonuçları (karşılaştırma betiği bunu okur)
  results/runs.csv                 çalışma başına bir satır (run_id'ye göre güncellenir, çoğaltılmaz)
  results/<run_id>/                metrics.json, per_class.csv, confusion_matrix.csv, predictions.csv
  results/summary.csv              kol başına test macro-F1 / accuracy (ort ± std) ve processed − original farkı
  results/test_metrics_summary.csv kol ve metrik başına ort ± std, min, maks (bütün metrikler)
  results/figures/<kol>/*.png      modelin test görselleri (src/report.py)
  results/label_map.json, results/resolved_config.yaml, results/test_report.json (eksik çalışmalar)
Argüman almaz; bütün ayarlar config.yaml'dadır.
"""

from __future__ import annotations

import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TRAINING_COMPLETE_FILENAME = "training_complete.json"
TEST_REPORT_FILENAME = "test_report.json"


def _f(v: Any) -> str:
    return "—" if v is None else f"{v:.4f}"


def main() -> int:
    import timm
    import torch

    from src.config import ConfigError, load_config, write_resolved_config
    from src.data import LABEL_MAP_FILENAME, DataError, build_dataset, build_loader, load_label_map, scan_split
    from src.engine import BEST_CKPT_FILENAME, RUN_SUMMARY_FILENAME, TRAIN_LOG_FILENAME, load_checkpoint
    from src.evaluate import (build_summary_rows, compute_test_metrics, make_run_id, predict, read_runs_csv,
                              upsert_runs_csv, write_run_outputs, write_summary_csv)
    from src.model import ModelError, build_model
    from src.report import (FIGURES_DIRNAME, METRIC_SUMMARY_FILENAME, build_arm_block, build_no_optuna_payload,
                            build_run_record, make_model_figures, no_optuna_filename, read_train_log,
                            split_fingerprint, write_metric_summary_csv, write_no_optuna)
    from src.utils import (RuntimeSetupError, count_parameters, environment_summary, now_iso, read_json,
                           resolve_amp_dtype, resolve_device, setup_logging, write_json)

    log = setup_logging()
    try:
        cfg = load_config()
    except ConfigError as e:
        log.error("config.yaml yüklenemedi:\n%s", e)
        return 1
    log.info("config.yaml yüklendi | step=test | common_config_hash=%s", cfg.common_config_hash)

    try:
        # ---- koruma ---------------------------------------------------------------------
        fold_dir = cfg.output.output_root / f"fold{cfg.data.fold_id}"
        complete_path = fold_dir / TRAINING_COMPLETE_FILENAME
        if not complete_path.exists():
            raise RuntimeSetupError(
                f"Test reddedildi: {complete_path} yok. Önce bütün eğitim çalışmaları bitmeli "
                "(python scripts/train.py --step train)."
            )
        complete = read_json(complete_path)
        if complete.get("common_config_hash") != cfg.common_config_hash:
            raise RuntimeSetupError(
                f"training_complete.json farklı bir common_config_hash ile üretilmiş "
                f"({complete.get('common_config_hash')}, config {cfg.common_config_hash}). Ayarlar eğitimden sonra değişmiş."
            )
        label_map_path = cfg.output.output_root / LABEL_MAP_FILENAME
        if not label_map_path.exists():
            raise DataError(f"{label_map_path} yok; eğitimdeki etiket eşlemesi gerekir.")
        label_map = load_label_map(label_map_path)
        classes = [n for n, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
        device = resolve_device(cfg.runtime.device)
        amp_dtype = resolve_amp_dtype(cfg.train.amp_dtype, device)

        results_root = cfg.output.results_root
        results_root.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(label_map_path, results_root / LABEL_MAP_FILENAME)
        write_resolved_config(cfg, results_root, {"step": "test", "written_by": "scripts/test.py"})

        # ---- test setleri (kol başına bir kez taranır) ---------------------------------------
        test_scans = {arm: scan_split(cfg.data.split_dir(arm, "test"), label_map) for arm in cfg.data.arms}
        for arm, sc in test_scans.items():
            log.info("%-9s test  %6d görüntü | %s", arm, sc.total, sc.split_dir)
            if sc.total == 0:
                raise DataError(f"{arm}/test boş: {sc.split_dir}")
        if "original" in test_scans and "processed" in test_scans:
            if test_scans["original"].rel_paths != test_scans["processed"].rel_paths:
                log.warning("İki kolun test dosya listeleri farklı; kollar kendi test setinde değerlendirilir.")

        # ---- çalışmalar -------------------------------------------------------------------
        planned = [(arm, seed) for arm in cfg.data.arms for seed in cfg.train.seeds]
        rows: list[dict[str, Any]] = []
        missing: list[dict[str, str]] = []
        run_records: dict[str, list[dict[str, Any]]] = {}
        hyperparameters: dict[str, Any] | None = None
        n_params: int | None = None
        for i, (arm, seed) in enumerate(planned, 1):
            run_dir = cfg.run_dir(arm, seed)
            run_id = make_run_id(cfg.model.key, cfg.data.fold_id, arm, seed)
            ckpt_path = run_dir / BEST_CKPT_FILENAME
            summary_path = run_dir / RUN_SUMMARY_FILENAME
            if not ckpt_path.exists() or not summary_path.exists():
                what = " ".join(n for n, p in ((BEST_CKPT_FILENAME, ckpt_path), (RUN_SUMMARY_FILENAME, summary_path))
                                if not p.exists())
                missing.append({"run_id": run_id, "reason": f"eksik: {what}"})
                log.warning("[%d/%d] %s: checkpoint veya run_summary yok, atlanıyor", i, len(planned), run_id)
                continue
            rs = read_json(summary_path)
            if rs.get("common_config_hash") != cfg.common_config_hash:
                raise RuntimeSetupError(f"{summary_path}: common_config_hash farklı; test yapılmadı.")

            model = build_model(cfg, len(classes), pretrained=False).to(device)
            ckpt = load_checkpoint(ckpt_path, model, device, cfg)
            if ckpt.get("arm") != arm or ckpt.get("seed") != seed:
                raise RuntimeSetupError(f"{ckpt_path}: checkpoint {ckpt.get('arm')}/seed{ckpt.get('seed')} için, beklenen {arm}/seed{seed}")
            if n_params is None:
                n_params = count_parameters(model)["total"]

            ds = build_dataset(cfg, arm, "test", label_map, train=False, scan=test_scans[arm])
            loader = build_loader(cfg, ds, train=False, seed=seed, device=device, persistent_workers=False)
            pred = predict(model, loader, ds, device, amp_dtype)
            del loader
            if pred["rel_paths"] != test_scans[arm].rel_paths:
                raise RuntimeError(f"{run_id}: tahmin sırası test dosya listesiyle aynı değil")
            metrics = compute_test_metrics(pred["y_true"], pred["y_pred"], classes, probs=pred["probs"])

            meta = {"run_id": run_id, "model_key": cfg.model.key, "timm_id": cfg.model.timm_id, "arm": arm,
                    "seed": seed, "fold_id": cfg.data.fold_id, "checkpoint_path": str(ckpt_path),
                    "checkpoint_epoch": ckpt.get("epoch"), "best_epoch": rs.get("best_epoch"),
                    "val_macro_f1": rs.get("val_macro_f1"), "test_split_dir": str(test_scans[arm].split_dir),
                    "amp_dtype": str(amp_dtype) if amp_dtype else None, "common_config_hash": cfg.common_config_hash,
                    "evaluated_at": now_iso()}
            write_run_outputs(results_root / run_id, metrics, pred, classes, meta)
            hp = rs["hyperparameters"]
            if hyperparameters is None:
                hyperparameters = hp
            rows.append({
                "run_id": run_id, "model_key": cfg.model.key, "timm_id": cfg.model.timm_id, "n_params": n_params,
                "fold_id": cfg.data.fold_id, "arm": arm, "seed": seed, "lr": hp["lr"],
                "weight_decay": hp["weight_decay"], "label_smoothing": hp["label_smoothing"],
                "drop_path_rate": hp["drop_path_rate"], "batch_size": hp["batch_size"], "epochs": hp["epochs"],
                "common_config_hash": cfg.common_config_hash, "best_epoch": rs["best_epoch"],
                "val_macro_f1": rs["val_macro_f1"], "test_macro_f1": metrics["macro_f1"],
                "test_accuracy": metrics["accuracy"], "test_balanced_accuracy": metrics["balanced_accuracy"],
                "test_mcc": metrics["mcc"], "n_test": metrics["n"], "checkpoint_path": str(ckpt_path),
                "timm_version": timm.__version__, "torch_version": str(torch.__version__),
            })
            run_records.setdefault(arm, []).append(build_run_record(
                seed=seed, run_id=run_id, run_summary=rs, checkpoint_epoch=ckpt.get("epoch"), metrics=metrics,
                pred=pred, history=read_train_log(run_dir / TRAIN_LOG_FILENAME)))
            log.info("[%d/%d] %s | test mF1 %.4f | acc %.4f | bal.acc %.4f | mcc %.4f | AUC %s | ECE %s | n=%d",
                     i, len(planned), run_id, metrics["macro_f1"], metrics["accuracy"],
                     metrics["balanced_accuracy"], metrics["mcc"], _f(metrics.get("macro_auc_ovr")),
                     _f(metrics.get("ece")), metrics["n"])
            del model

        # ---- toplu dosyalar ----------------------------------------------------------------
        runs_csv = results_root / "runs.csv"
        n_rows = upsert_runs_csv(runs_csv, rows) if rows else 0
        all_rows = read_runs_csv(runs_csv)
        summary_rows = build_summary_rows(all_rows, cfg.data.arms)
        write_summary_csv(results_root / "summary.csv", summary_rows)

        # ---- <model_key>_no_optuna.json + model başına grafikler ------------------------------
        no_optuna_path: Path | None = None
        figures: list[Path] = []
        if run_records:
            arm_blocks: dict[str, Any] = {}
            for arm, recs in run_records.items():
                fingerprints = {
                    split: split_fingerprint(scan_split(cfg.data.split_dir(arm, split), label_map).samples)
                    for split in ("train", "val")
                }
                fingerprints["test"] = split_fingerprint(test_scans[arm].samples)
                arm_blocks[arm] = build_arm_block(
                    classes=classes, test_split_dir=test_scans[arm].split_dir, rel_paths=test_scans[arm].rel_paths,
                    y_true=[s.label for s in test_scans[arm].samples], fingerprints=fingerprints, runs=recs)
            env = environment_summary()
            payload = build_no_optuna_payload(
                model_key=cfg.model.key, timm_id=cfg.model.timm_id, n_params=n_params, fold_id=cfg.data.fold_id,
                common_config_hash=cfg.common_config_hash, classes=classes, hyperparameters=hyperparameters or {},
                arms=arm_blocks, missing_runs=missing, created_at=now_iso(),
                environment={k: env[k] for k in ("python", "platform", "torch", "timm", "sklearn", "cuda_runtime",
                                                 "gpu_names")} | {"amp_dtype": str(amp_dtype) if amp_dtype else None})
            no_optuna_path = write_no_optuna(cfg.project_root / no_optuna_filename(cfg.model.key), payload)
            write_metric_summary_csv(results_root / METRIC_SUMMARY_FILENAME, payload)
            figures = make_model_figures(payload, results_root / FIGURES_DIRNAME)

        report = {"evaluated_now": len(rows), "runs_csv_rows": n_rows or len(all_rows), "planned": len(planned),
                  "missing_runs": missing, "common_config_hash": cfg.common_config_hash,
                  "no_optuna_file": str(no_optuna_path) if no_optuna_path else None,
                  "figures": [str(p) for p in figures], "finished_at": now_iso()}
        write_json(results_root / TEST_REPORT_FILENAME, report)

        log.info("-" * 78)
        for r in summary_rows:
            log.info("%-26s n=%d | test mF1 %.4f ± %.4f | acc %.4f ± %.4f", r["arm"], r["n_runs"],
                     r["test_macro_f1_mean"], r["test_macro_f1_std"], r["test_accuracy_mean"], r["test_accuracy_std"])
        log.info("runs.csv: %d satır | eksik çalışma: %s", len(all_rows), [m["run_id"] for m in missing] or "yok")
        log.info("no_optuna dosyası -> %s", no_optuna_path or "yazılmadı (test edilen çalışma yok)")
        log.info("grafikler: %d dosya -> %s", len(figures), results_root / FIGURES_DIRNAME)
        log.info("results -> %s", results_root)
        return 0 if not missing else 1
    except (ConfigError, DataError, ModelError, RuntimeSetupError) as e:
        log.error("%s: %s", type(e).__name__, e)
        return 1
    except Exception:  # noqa: BLE001
        log.error("beklenmeyen hata:\n%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
