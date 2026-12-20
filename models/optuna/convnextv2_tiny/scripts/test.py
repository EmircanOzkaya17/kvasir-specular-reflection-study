"""Test ve raporlama (Optuna aşaması):  python scripts/test.py

Koruma: outputs/fold<id>/final_selection.json yoksa, tamamlanmamışsa ya da common_config_hash /
search_settings_hash config.yaml ile uyuşmuyorsa çalışmaz (önce: python scripts/tune.py --step final).
YALNIZCA son eğitimde seçilen adayın best.pt dosyası yüklenir ve kendi kolunun test setinde bir kez
değerlendirilir; diğer adaylar teste hiç sokulmaz. Dönüşüm yalnızca resize + normalizasyon. Test sonucuna bakılarak
hiçbir ayar, checkpoint seçimi veya hiperparametre değiştirilmez.

Çıktılar (aşama 1 ile aynı şema; bu dosya üç model klasöründe birebir aynıdır):
  <proje kökü>/<model_key>_optuna.json  seçilen modelin test sonuçları + optuna bölümü (src/optuna_report.py);
                                   yapı report.build_no_optuna_payload ile aynı, report.write_no_optuna ile yazılır
  results/runs.csv                 çalışma başına bir satır (seçilen aday; lr, weight_decay, label_smoothing,
                                   drop_path_rate sütunlarında seçilen değerler)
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

TEST_REPORT_FILENAME = "test_report.json"


def _f(v: Any) -> str:
    return "—" if v is None else f"{v:.4f}"


def main() -> int:
    import timm
    import torch

    from src.config import SEARCH_PARAMS, ConfigError, load_config, write_resolved_config
    from src.data import LABEL_MAP_FILENAME, DataError, build_dataset, build_loader, load_label_map, scan_split
    from src.engine import BEST_CKPT_FILENAME, RUN_SUMMARY_FILENAME, TRAIN_LOG_FILENAME, load_checkpoint
    from src.evaluate import (build_summary_rows, compute_test_metrics, make_run_id, predict, read_runs_csv,
                              upsert_runs_csv, write_run_outputs, write_summary_csv)
    from src.model import ModelError, build_model
    from src.optuna_report import (build_optuna_payload, build_optuna_section, final_selection_path,
                                   optuna_results_filename)
    from src.report import (FIGURES_DIRNAME, METRIC_SUMMARY_FILENAME, build_arm_block, build_no_optuna_payload,
                            build_run_record, make_model_figures, read_train_log, split_fingerprint,
                            write_metric_summary_csv, write_no_optuna)
    from src.search import (SearchError, close_storage, open_or_create_study, open_storage, restore_if_needed,
                            storage_paths, study_name)
    from src.utils import (RuntimeSetupError, count_parameters, environment_summary, now_iso, read_json,
                           resolve_amp_dtype, resolve_device, setup_logging, write_json)

    log = setup_logging()
    try:
        cfg = load_config()
    except ConfigError as e:
        log.error("config.yaml yüklenemedi:\n%s", e)
        return 1
    log.info("config.yaml yüklendi | step=test | common_config_hash=%s | search_settings_hash=%s",
             cfg.common_config_hash, cfg.search_settings_hash)

    try:
        # ---- koruma: son eğitim bitti mi, ayarlar aynı mı ------------------------------------
        selection_path = final_selection_path(cfg)
        if not selection_path.exists():
            raise RuntimeSetupError(
                f"Test reddedildi: {selection_path} yok. Önce son eğitim bitmeli (python scripts/tune.py --step final)."
            )
        selection = read_json(selection_path)
        if not selection.get("complete"):
            raise RuntimeSetupError(f"{selection_path}: son eğitim tamamlanmamış; test yapılmadı.")
        for key in ("common_config_hash", "search_settings_hash"):
            if selection.get(key) != getattr(cfg, key):
                raise RuntimeSetupError(
                    f"final_selection.json farklı bir {key} ile üretilmiş ({selection.get(key)}, config "
                    f"{getattr(cfg, key)}). Ayarlar son eğitimden sonra değişmiş; test yapılmadı."
                )
        selected = selection["selected"]
        arm, seed = selection["arm"], int(selection["seed"])
        if arm not in cfg.data.arms or seed not in cfg.train.seeds:
            raise RuntimeSetupError(f"final_selection.json kolu/tohumu ({arm}/seed{seed}) config ile uyuşmuyor.")
        log.info("Seçilen aday: deneme #%d (sıra %d) | tam bütçe val mF1 %.4f | %s", selected["trial"],
                 selected["rank"], selected["full_val_macro_f1"], selected["run_dir"])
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

        # ---- optuna bölümü: study salt okunur açılır (test setinden önce; eksikse test yapılmaz) --
        paths = storage_paths(study_name(cfg), cfg.output.optuna_dir, cfg.output.optuna_work_dir)
        restore_if_needed(paths, log)
        if not paths.work_db.exists():
            raise SearchError(f"Study dosyası yok: {paths.work_db}")
        storage = open_storage(paths)
        try:
            study, _ = open_or_create_study(cfg, storage, paths.work_db.stem, log, create=False, record_session=False)
            optuna_section = build_optuna_section(cfg, study, selection)
        finally:
            close_storage(storage)

        # ---- test seti (yalnızca seçilen adayın kolu) ----------------------------------------
        test_scans = {arm: scan_split(cfg.data.split_dir(arm, "test"), label_map)}
        log.info("%-9s test  %6d görüntü | %s", arm, test_scans[arm].total, test_scans[arm].split_dir)
        if test_scans[arm].total == 0:
            raise DataError(f"{arm}/test boş: {test_scans[arm].split_dir}")

        # ---- yalnızca seçilen aday ---------------------------------------------------------
        rows: list[dict[str, Any]] = []
        missing: list[dict[str, str]] = []
        run_records: dict[str, list[dict[str, Any]]] = {}
        run_dir = Path(selected["run_dir"])
        run_id = make_run_id(cfg.model.key, cfg.data.fold_id, arm, seed)
        ckpt_path = run_dir / BEST_CKPT_FILENAME
        summary_path = run_dir / RUN_SUMMARY_FILENAME
        for pth in (ckpt_path, summary_path):
            if not pth.exists():
                raise RuntimeSetupError(f"Seçilen adayın dosyası yok: {pth}. Son eğitimi yeniden çalıştırın.")
        rs = read_json(summary_path)
        for key in ("common_config_hash", "search_settings_hash"):
            if rs.get(key) != getattr(cfg, key):
                raise RuntimeSetupError(f"{summary_path}: {key} farklı; test yapılmadı.")
        applied = rs.get("train_overrides") or {}
        if any(applied.get(p) != selected["params"][p] for p in SEARCH_PARAMS):
            raise RuntimeSetupError(f"{summary_path}: uygulanan parametreler ({applied}) seçilen adayınkiyle "
                                    f"({selected['params']}) aynı değil; test yapılmadı.")
        hyperparameters = rs["hyperparameters"]  # seçilen değerlerle çözümlenmiş tam train bloğu (+ input, augment)

        model = build_model(cfg, len(classes), pretrained=False).to(device)
        ckpt = load_checkpoint(ckpt_path, model, device, cfg)
        if ckpt.get("arm") != arm or ckpt.get("seed") != seed:
            raise RuntimeSetupError(f"{ckpt_path}: checkpoint {ckpt.get('arm')}/seed{ckpt.get('seed')} için, "
                                    f"beklenen {arm}/seed{seed}")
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
                "search_settings_hash": cfg.search_settings_hash, "optuna_trial": selected["trial"],
                "optuna_params": selected["params"], "evaluated_at": now_iso()}
        write_run_outputs(results_root / run_id, metrics, pred, classes, meta)
        hp = hyperparameters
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
        log.info("%s (deneme #%d) | test mF1 %.4f | acc %.4f | bal.acc %.4f | mcc %.4f | AUC %s | ECE %s | n=%d",
                 run_id, selected["trial"], metrics["macro_f1"], metrics["accuracy"], metrics["balanced_accuracy"],
                 metrics["mcc"], _f(metrics.get("macro_auc_ovr")), _f(metrics.get("ece")), metrics["n"])
        del model

        # ---- toplu dosyalar ----------------------------------------------------------------
        runs_csv = results_root / "runs.csv"
        n_rows = upsert_runs_csv(runs_csv, rows) if rows else 0
        all_rows = read_runs_csv(runs_csv)
        summary_rows = build_summary_rows(all_rows, [arm])
        write_summary_csv(results_root / "summary.csv", summary_rows)

        # ---- <model_key>_optuna.json + model başına grafikler ---------------------------------
        results_file: Path | None = None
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
            payload = build_optuna_payload(payload, cfg=cfg, hyperparameters=hyperparameters,
                                           optuna_section=optuna_section)
            results_file = write_no_optuna(cfg.project_root / optuna_results_filename(cfg.model.key), payload)
            write_metric_summary_csv(results_root / METRIC_SUMMARY_FILENAME, payload)
            figures = make_model_figures(payload, results_root / FIGURES_DIRNAME)

        report = {"evaluated_now": len(rows), "runs_csv_rows": n_rows or len(all_rows), "planned": 1,
                  "evaluated_run_dirs": [str(run_dir)], "selected_trial": selected["trial"],
                  "not_tested_candidates": [c["run_dir"] for c in selection["candidates"]
                                            if c["trial"] != selected["trial"]],
                  "missing_runs": missing, "common_config_hash": cfg.common_config_hash,
                  "search_settings_hash": cfg.search_settings_hash,
                  "optuna_results_file": str(results_file) if results_file else None,
                  "figures": [str(p) for p in figures], "finished_at": now_iso()}
        write_json(results_root / TEST_REPORT_FILENAME, report)

        log.info("-" * 78)
        for r in summary_rows:
            log.info("%-26s n=%d | test mF1 %.4f ± %.4f | acc %.4f ± %.4f", r["arm"], r["n_runs"],
                     r["test_macro_f1_mean"], r["test_macro_f1_std"], r["test_accuracy_mean"], r["test_accuracy_std"])
        log.info("runs.csv: %d satır | eksik çalışma: %s", len(all_rows), [m["run_id"] for m in missing] or "yok")
        log.info("optuna sonuç dosyası -> %s", results_file or "yazılmadı (test edilen çalışma yok)")
        log.info("grafikler: %d dosya -> %s", len(figures), results_root / FIGURES_DIRNAME)
        log.info("results -> %s", results_root)
        return 0 if not missing else 1
    except (ConfigError, DataError, ModelError, RuntimeSetupError, SearchError) as e:
        log.error("%s: %s", type(e).__name__, e)
        return 1
    except Exception:  # noqa: BLE001
        log.error("beklenmeyen hata:\n%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
