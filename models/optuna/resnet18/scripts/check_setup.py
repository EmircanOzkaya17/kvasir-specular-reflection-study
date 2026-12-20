"""Kurulum kontrolü (tek komut):  python scripts/check_setup.py

Sırayla:
  1. config.yaml yüklenir ve doğrulanır (yer tutucu yollar -> anlaşılır hata).
  2. Ortam: timm sürümü, kimlik timm.list_models(pretrained=True) içinde mi, cihaz, bf16.
  3. Veri: etiket eşlemesi (original/train), bölüm ve sınıf başına sayılar (iki kol),
     iki kolda aynı göreli dosya yolları var mı.
  4. Model: ağırlıklar indirilip yüklenir; parametre sayısı, sınıflandırıcı katman adı (fc),
     eğitilebilirlik, drop_path_rate kabulü, gövde ağırlıkları pretrained + başlık yeniden kurulmuş
     mu (verify_pretrained_transfer), pretrained_cfg ile config farkları.
  5. İleri geçiş: iki koldan birer eğitim batch'i, bf16 autocast; şekiller ve sonluluk.
     Ek olarak tek bir geri yayılım (optimizer adımı yok) ile gradyan akışı doğrulanır.
  6. Sızıntı taraması: original kolun train/val/test bölümleri arasında pHash yakın kopya
     (yalnızca rapor). Test klasörü burada yalnızca dosya listesi ve tarama için okunur.
  7. Arama (aşama 2): optuna sürümü, search_settings_hash ve common_config_hash; arama uzayı tablosu ve
     ilk 3 başlangıç yapılandırması (RandomSampler(seed=sampler.seed), bellekte geçici study, dosya yazılmaz);
     drop_path_rate arama üst sınırıyla model kurulabiliyor mu ve DropPath modülleri etkin mi;
     output.optuna_dir (ve verilmişse optuna_work_dir) yazılabilir mi.

Sonuç: outputs/setup_check.json, outputs/label_map.json, outputs/resolved_config.yaml,
       outputs/leak_check_pairs.csv (bulgu varsa). Çıkış kodu: 0 = bütün kontroller geçti.
Komut satırı argümanı yoktur; bütün ayarlar config.yaml'dadır.
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import optuna  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.config import SPLITS, Config, ConfigError, load_config, override_train, write_resolved_config  # noqa: E402
from src.data import (  # noqa: E402
    LABEL_MAP_FILENAME,
    DataError,
    SplitScan,
    build_dataset,
    build_loader,
    compare_arms,
    ensure_label_map,
    leak_scan,
    resize_interpolation_name,
    scan_split,
)
from src.model import (  # noqa: E402
    ModelError,
    all_parameters_trainable,
    build_model,
    check_drop_path_accepted,
    classifier_name,
    drop_path_stats,
    pretrained_cfg_diff,
    pretrained_id_available,
    similar_pretrained_ids,
    verify_pretrained_transfer,
)
from src.search import search_space_table, startup_params  # noqa: E402
from src.utils import (  # noqa: E402
    RuntimeSetupError,
    count_parameters,
    device_description,
    environment_summary,
    now_iso,
    resolve_amp_dtype,
    resolve_device,
    set_seed,
    setup_logging,
    write_json,
)

SETUP_CHECK_FILENAME = "setup_check.json"
LEAK_PAIRS_FILENAME = "leak_check_pairs.csv"
MAX_PAIRS_IN_JSON = 200
STARTUP_CONFIGS_SHOWN = 3  # raporda gösterilen başlangıç yapılandırması sayısı (yalnızca rapor)


class CheckFailed(RuntimeError):
    """Kontrol zinciri durduruldu (kural 4 veya veri hatası)."""


# ---------------------------------------------------------------------------
# 2. Ortam
# ---------------------------------------------------------------------------


def check_environment(cfg: Config, log) -> tuple[dict[str, Any], torch.device, torch.dtype | None]:
    env = environment_summary()
    timm_id = cfg.model.timm_id
    available = pretrained_id_available(timm_id)
    report: dict[str, Any] = {
        **env,
        "timm_id": timm_id,
        "timm_id_in_list_models_pretrained": available,
    }
    if not available:
        report["similar_pretrained_ids"] = similar_pretrained_ids(timm_id)
        report["ok"] = False
        raise CheckFailed(
            f"Kural 4: model.timm_id={timm_id!r} timm {timm.__version__} içinde pretrained listesinde yok. "
            f"Benzer kimlikler: {report['similar_pretrained_ids']}. Kimliği veya timm sürümünü doğrulayın; "
            "başka modele geçiş yalnızca açık onayla."
        )
    device = resolve_device(cfg.runtime.device)
    amp_dtype = resolve_amp_dtype(cfg.train.amp_dtype, device)
    report["device"] = device_description(device)
    report["amp_dtype"] = str(amp_dtype) if amp_dtype is not None else None
    report["deterministic"] = cfg.runtime.deterministic
    report["ok"] = True
    log.info("Ortam: python %s | torch %s | timm %s | optuna %s | cihaz %s | amp %s",
             env["python"], env["torch"], env["timm"], env["optuna"], report["device"].get("name", device),
             report["amp_dtype"])
    return report, device, amp_dtype


# ---------------------------------------------------------------------------
# 3. Veri
# ---------------------------------------------------------------------------


def check_data(cfg: Config, out_dir: Path, log) -> tuple[dict[str, Any], dict[str, int], dict[str, dict[str, SplitScan]]]:
    report: dict[str, Any] = {"layout": cfg.data.layout, "arms": list(cfg.data.arms), "warnings": [], "problems": []}

    if "original" not in cfg.data.arms:
        raise CheckFailed("Etiket eşlemesi original kolun eğitim klasöründen üretilir; data.arms içinde 'original' olmalı.")
    train_dir = cfg.data.split_dir("original", "train")
    label_map_path = out_dir / LABEL_MAP_FILENAME
    label_map, created = ensure_label_map(train_dir, label_map_path)
    report["label_map"] = {
        "path": str(label_map_path),
        "created_now": created,
        "num_classes": len(label_map),
        "classes": [n for n, _ in sorted(label_map.items(), key=lambda kv: kv[1])],
        "source_train_dir": str(train_dir),
    }
    log.info("Etiket eşlemesi: %d sınıf -> %s", len(label_map), label_map_path)

    scans: dict[str, dict[str, SplitScan]] = {}
    counts_report: dict[str, Any] = {}
    for arm in cfg.data.arms:
        scans[arm] = {}
        counts_report[arm] = {}
        for split in SPLITS:
            split_dir = cfg.data.split_dir(arm, split)
            scan = scan_split(split_dir, label_map)  # eşlemede olmayan sınıf -> DataError
            scans[arm][split] = scan
            counts_report[arm][split] = {
                "path": str(split_dir),
                "total": scan.total,
                "per_class": scan.counts,
                "missing_classes": scan.missing_classes,
                "skipped_non_image_files": scan.skipped_files,
                "skipped_examples": scan.skipped_examples,
            }
            if scan.total == 0:
                report["problems"].append(f"{arm}/{split}: hiç görüntü yok ({split_dir})")
            zero = [c for c, n in scan.counts.items() if n == 0]
            if zero:
                msg = f"{arm}/{split}: görüntüsü olmayan sınıf(lar): {zero}"
                (report["problems"] if split == "train" else report["warnings"]).append(msg)
            if scan.skipped_files:
                report["warnings"].append(
                    f"{arm}/{split}: {scan.skipped_files} görüntü olmayan dosya atlandı (ör. {scan.skipped_examples})"
                )
            log.info("%-9s %-5s %6d görüntü | %s", arm, split, scan.total, split_dir)
    report["counts"] = counts_report

    if "original" in scans and "processed" in scans:
        cmp_report = {}
        for split in SPLITS:
            cmp_report[split] = compare_arms(scans["original"][split], scans["processed"][split])
            if not cmp_report[split]["identical"]:
                report["problems"].append(
                    f"{split}: iki kolun göreli dosya yolları farklı "
                    f"(processed'de eksik {cmp_report[split]['missing_in_processed']}, "
                    f"fazla {cmp_report[split]['extra_in_processed']})"
                )
        report["arm_comparison"] = cmp_report
        log.info("Kol karşılaştırması: %s",
                 {s: ("aynı" if r["identical"] else "FARKLI") for s, r in cmp_report.items()})

    report["ok"] = not report["problems"]
    return report, label_map, scans


# ---------------------------------------------------------------------------
# 4. Model
# ---------------------------------------------------------------------------


def check_model(cfg: Config, num_classes: int, device: torch.device, log) -> tuple[dict[str, Any], torch.nn.Module]:
    report: dict[str, Any] = {"timm_id": cfg.model.timm_id, "pretrained": cfg.model.pretrained,
                              "create_kwargs": dict(cfg.model.create_kwargs), "num_classes": num_classes}
    t0 = time.perf_counter()
    model = build_model(cfg, num_classes)  # ModelError -> dur (kural 4)
    report["build_seconds"] = round(time.perf_counter() - t0, 2)
    report["model_class"] = type(model).__name__

    report["parameters"] = count_parameters(model)
    report["classifier_layer"] = classifier_name(model)
    clf = model.get_classifier()
    report["classifier_module"] = (
        f"{type(clf).__name__}(in={getattr(clf, 'in_features', None)}, out={getattr(clf, 'out_features', None)})"
    )

    all_trainable, frozen = all_parameters_trainable(model)
    report["finetune"] = cfg.train.finetune
    report["all_parameters_trainable"] = all_trainable
    report["frozen_parameter_names"] = frozen[:20]
    expected_all = cfg.train.finetune == "full"

    problems: list[str] = []

    # Gövde pretrained mi, başlık yeniden kurulmuş mu? (model henüz CPU'da)
    if cfg.model.pretrained:
        t1 = time.perf_counter()
        transfer = verify_pretrained_transfer(model, cfg, num_classes)
        transfer["seconds"] = round(time.perf_counter() - t1, 2)
        report["pretrained_transfer"] = transfer
        report["weights_loaded"] = bool(transfer["body_identical_to_pretrained"])
        problems.extend(transfer["problems"])
    else:
        report["pretrained_transfer"] = {"skipped": "model.pretrained: false"}
        report["weights_loaded"] = False

    drop_path = check_drop_path_accepted(cfg, num_classes)
    report["drop_path"] = drop_path
    report["pretrained_cfg_vs_config"] = pretrained_cfg_diff(model, cfg, resize_interpolation_name(cfg.input))

    if all_trainable != expected_all:
        problems.append(f"finetune={cfg.train.finetune} ama all_parameters_trainable={all_trainable}")
    if not drop_path["accepted"]:
        problems.append("drop_path_rate model tarafından kabul edilmedi")
    report["problems"] = problems
    report["ok"] = not problems

    model.to(device)
    log.info("Model: %s (%s) | parametre %s | sınıflandırıcı '%s' %s | hepsi eğitilebilir: %s",
             cfg.model.timm_id, report["model_class"], f"{report['parameters']['total']:,}",
             report["classifier_layer"], report["classifier_module"], all_trainable)
    if cfg.model.pretrained:
        tr = report["pretrained_transfer"]
        log.info("Ağırlık aktarımı: gövde %d tensör pretrained ile aynı: %s | başlık yeniden kuruldu: %s "
                 "(w std %.4f, |w| maks %.4f, bias sıfır: %s)",
                 tr["body_tensors_compared"], tr["body_identical_to_pretrained"], tr["head_reinitialized"],
                 tr["head_init_stats"]["weight_std"] or 0.0, tr["head_init_stats"]["weight_abs_max"] or 0.0,
                 tr["head_init_stats"]["bias_all_zero"])
    log.info("drop_path_rate kabul: %s (imzada: %s, sonda %.2f ile etkin DropPath %s/%s blok)",
             drop_path["accepted"], drop_path["constructor_accepts_drop_path_rate"], drop_path["probe_rate"],
             drop_path["drop_path_modules_active_in_probe"], drop_path["blocks_total"])
    diffs = report["pretrained_cfg_vs_config"]["differences"]
    log.info("pretrained_cfg farkları: %s", diffs if diffs else "yok")
    return report, model


# ---------------------------------------------------------------------------
# 5. İleri geçiş
# ---------------------------------------------------------------------------


def _tensor_stats(t: torch.Tensor) -> dict[str, Any]:
    tf = t.detach().float()
    return {"min": round(tf.min().item(), 4), "max": round(tf.max().item(), 4), "mean": round(tf.mean().item(), 4),
            "finite": bool(torch.isfinite(tf).all().item())}


def check_forward(cfg: Config, model: torch.nn.Module, label_map: dict[str, int],
                  scans: dict[str, dict[str, SplitScan]], device: torch.device,
                  amp_dtype: torch.dtype | None, log) -> dict[str, Any]:
    seed = cfg.train.seeds[0]
    size = cfg.input.size
    report: dict[str, Any] = {"seed": seed, "amp_dtype": str(amp_dtype) if amp_dtype else None,
                              "split_used": "train", "arms": {}, "problems": []}
    batch_rel_paths: dict[str, list[str]] = {}
    use_amp = amp_dtype is not None

    for arm in cfg.data.arms:
        ds = build_dataset(cfg, arm, "train", label_map, train=True, scan=scans[arm]["train"])
        loader = build_loader(cfg, ds, train=True, seed=seed, device=device, persistent_workers=False)
        t0 = time.perf_counter()
        x, y, idx = next(iter(loader))
        load_s = time.perf_counter() - t0
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        expected_batch = min(cfg.train.batch_size, len(ds))

        # --- ileri geçiş (eval, no_grad, autocast) --------------------------------
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        # --- gradyan akışı: tek geri yayılım, optimizer adımı yok ----------------
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            train_logits = model(x)
        loss = F.cross_entropy(train_logits.float(), y, label_smoothing=cfg.train.label_smoothing)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        grads_present = sum(1 for g in grads if g is not None)
        grads_finite = all(torch.isfinite(g).all().item() for g in grads if g is not None)
        model.zero_grad(set_to_none=True)
        model.eval()

        rel = [ds.samples[int(i)].rel_path for i in idx.tolist()]
        batch_rel_paths[arm] = rel
        hist = torch.bincount(y.cpu(), minlength=len(label_map)).tolist()
        arm_report = {
            "input_shape": list(x.shape),
            "input_dtype": str(x.dtype),
            "expected_input_shape": [expected_batch, 3, size, size],
            "output_shape": list(logits.shape),
            "output_dtype": str(logits.dtype),
            "expected_output_shape": [expected_batch, len(label_map)],
            "input_stats": _tensor_stats(x),
            "output_stats": _tensor_stats(logits),
            "loss_one_batch": round(loss.item(), 4),
            "grad_tensors_present": grads_present,
            "grad_tensors_expected": len(grads),
            "grads_finite": grads_finite,
            "batch_label_histogram": hist,
            "batch_first_paths": rel[:5],
            "batch_load_seconds": round(load_s, 2),
        }
        if arm_report["input_shape"] != arm_report["expected_input_shape"]:
            report["problems"].append(f"{arm}: girdi şekli {arm_report['input_shape']} != {arm_report['expected_input_shape']}")
        if arm_report["output_shape"] != arm_report["expected_output_shape"]:
            report["problems"].append(f"{arm}: çıktı şekli {arm_report['output_shape']} != {arm_report['expected_output_shape']}")
        if not arm_report["output_stats"]["finite"]:
            report["problems"].append(f"{arm}: çıktıda sonlu olmayan değer")
        if not grads_finite or grads_present != len(grads):
            report["problems"].append(f"{arm}: gradyanlar eksik veya sonlu değil ({grads_present}/{len(grads)})")
        if expected_batch < cfg.train.batch_size:
            report["problems"].append(
                f"{arm}: eğitim kümesi ({len(ds)}) batch_size ({cfg.train.batch_size}) değerinden küçük"
            )
        report["arms"][arm] = arm_report
        log.info("%-9s ileri geçiş: girdi %s -> çıktı %s (%s) | sonlu: %s | loss %.4f | grad sonlu: %s",
                 arm, arm_report["input_shape"], arm_report["output_shape"], arm_report["output_dtype"],
                 arm_report["output_stats"]["finite"], loss.item(), grads_finite)

    if len(batch_rel_paths) == 2:
        same = batch_rel_paths["original"] == batch_rel_paths["processed"]
        report["same_sample_order_across_arms"] = same
        if not same:
            report["problems"].append("aynı tohumla iki kolda farklı örnek sırası (dosya listeleri farklı mı?)")
    if device.type == "cuda":
        report["cuda_max_memory_allocated_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    report["ok"] = not report["problems"]
    return report


# ---------------------------------------------------------------------------
# 6. Sızıntı taraması
# ---------------------------------------------------------------------------


def check_leak(cfg: Config, scans: dict[str, dict[str, SplitScan]], out_dir: Path, log) -> dict[str, Any]:
    lc = cfg.data.leak_check
    if not lc.enabled:
        log.info("Sızıntı taraması kapalı (data.leak_check.enabled: false)")
        return {"enabled": False, "ok": True}
    t0 = time.perf_counter()
    result = leak_scan(scans["original"], lc.phash_max_distance, cfg.data.num_workers)
    result["enabled"] = True
    result["arm"] = "original"
    result["seconds"] = round(time.perf_counter() - t0, 1)
    pairs = result.pop("pairs")
    if pairs:
        csv_path = out_dir / LEAK_PAIRS_FILENAME
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
            w.writeheader()
            w.writerows(pairs)
        result["pairs_csv"] = str(csv_path)
    result["pairs_in_json"] = pairs[:MAX_PAIRS_IN_JSON]
    result["pairs_truncated_in_json"] = len(pairs) > MAX_PAIRS_IN_JSON
    result["ok"] = True  # yalnızca rapor; bulgu kontrolü başarısız saymaz
    result["has_findings"] = len(pairs) > 0
    log.info("Sızıntı taraması (pHash <= %d): %d çift (hash eşit: %d, sınıflar arası: %d) | %.1fs",
             lc.phash_max_distance, len(pairs), result["pairs_exact_or_identical_hash"],
             result["pairs_cross_class"], result["seconds"])
    return result


# ---------------------------------------------------------------------------
# 7. Arama (aşama 2)
# ---------------------------------------------------------------------------


def _check_writable(path: Path) -> dict[str, Any]:
    """Klasörü oluşturur (yoksa) ve içine geçici bir dosya yazıp siler."""
    probe = path / f".write_probe_{os.getpid()}"
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        ok = probe.read_text(encoding="utf-8") == "ok"
        probe.unlink()
        return {"path": str(path), "writable": ok}
    except OSError as e:
        return {"path": str(path), "writable": False, "error": f"{type(e).__name__}: {e}"}


def check_search(cfg: Config, num_classes: int, log) -> dict[str, Any]:
    oc = cfg.optuna
    report: dict[str, Any] = {
        "optuna_version": optuna.__version__,
        "search_settings_hash": cfg.search_settings_hash,
        "common_config_hash": cfg.common_config_hash,
        "objective": oc.objective,
        "direction": oc.direction,
        "n_trials": oc.n_trials,
        "trial_epochs": oc.trial_epochs,
        "trial_seed": oc.trial_seed,
        "final_top_k": oc.final_top_k,
        "final_epochs": cfg.train.epochs,
        "sampler": {"name": oc.sampler.name, "seed": oc.sampler.seed, "multivariate": oc.sampler.multivariate,
                    "n_startup_trials": oc.sampler.n_startup_trials},
        "pruner": {"name": oc.pruner.name, "n_startup_trials": oc.pruner.n_startup_trials,
                   "n_warmup_steps": oc.pruner.n_warmup_steps, "patience": oc.pruner.patience},
        "problems": [],
    }
    log.info("Arama: optuna %s | search_settings_hash=%s | common_config_hash=%s",
             optuna.__version__, cfg.search_settings_hash, cfg.common_config_hash)
    log.info("Bütçe: %d deneme x %d epoch (ısınma %d) | sampler %s (seed %d, multivariate %s, ilk %d rastgele) | "
             "pruner %s (startup %d, warmup %d, sabır %d) | son eğitim: en iyi %d x %d epoch",
             oc.n_trials, oc.trial_epochs, cfg.train.warmup_epochs, oc.sampler.name, oc.sampler.seed,
             oc.sampler.multivariate, oc.sampler.n_startup_trials, oc.pruner.name, oc.pruner.n_startup_trials,
             oc.pruner.n_warmup_steps, oc.pruner.patience, oc.final_top_k, cfg.train.epochs)

    # --- arama uzayı tablosu (suggest sırası) ------------------------------------------
    table = search_space_table(cfg)
    report["search_space"] = table
    log.info("Arama uzayı (suggest sırası):")
    log.info("  %-2s %-16s %-10s %-10s %s", "#", "parametre", "alt", "üst", "ölçek")
    for row in table:
        log.info("  %-2d %-16s %-10.3g %-10.3g %s", row["order"], row["name"], row["low"], row["high"], row["scale"])

    # --- ilk başlangıç yapılandırmaları (bellekte geçici study, dosya yazılmaz) ----------
    shown = min(STARTUP_CONFIGS_SHOWN, oc.sampler.n_startup_trials)
    first = startup_params(cfg, shown)
    again = startup_params(cfg, shown)
    report["startup_configs_first"] = first
    report["startup_configs_reproducible"] = first == again
    if first != again:
        report["problems"].append("aynı tohumla üretilen başlangıç yapılandırmaları farklı çıktı")
    log.info("İlk %d başlangıç yapılandırması (RandomSampler seed %d; tekrar üretimde aynı: %s):",
             shown, oc.sampler.seed, first == again)
    for i, conf in enumerate(first):
        log.info("  #%d  %s", i, "  ".join(f"{k}={v:.6g}" for k, v in conf.items()))

    # --- drop_path_rate arama üst sınırıyla model kurulumu ----------------------------------
    dpr_high = oc.search_space["drop_path_rate"].high
    cfg_hi = override_train(cfg, drop_path_rate=dpr_high)
    t0 = time.perf_counter()
    model_hi = build_model(cfg_hi, num_classes)  # aramadaki kurulum yolu (override_train -> build_model)
    stats = drop_path_stats(model_hi)
    del model_hi
    upper = {
        "drop_path_rate": dpr_high,
        "built": True,
        "build_seconds": round(time.perf_counter() - t0, 2),
        **stats,
        "max_drop_prob_matches_rate": math.isclose(stats["max_drop_prob"], dpr_high, rel_tol=1e-9, abs_tol=1e-12),
    }
    report["drop_path_upper_bound"] = upper
    if stats["drop_path_modules_active"] == 0:
        report["problems"].append(f"drop_path_rate={dpr_high} ile kurulan modelde etkin DropPath yok")
    if not upper["max_drop_prob_matches_rate"]:
        report["problems"].append(f"en büyük drop_prob {stats['max_drop_prob']} != drop_path_rate {dpr_high}")
    log.info("drop_path_rate üst sınırı %.2f: model kuruldu | etkin DropPath %d/%s blok | en büyük drop_prob %.4f",
             dpr_high, stats["drop_path_modules_active"], stats["blocks_total"], stats["max_drop_prob"])

    # --- yazılabilirlik ---------------------------------------------------------------------
    dirs = {"optuna_dir": _check_writable(cfg.output.optuna_dir)}
    if cfg.output.optuna_work_dir is not None:
        dirs["optuna_work_dir"] = _check_writable(cfg.output.optuna_work_dir)
    report["writable"] = dirs
    for key, r in dirs.items():
        if not r["writable"]:
            report["problems"].append(f"output.{key} yazılabilir değil: {r['path']} ({r.get('error')})")
        log.info("output.%s yazılabilir: %s (%s)", key, r["writable"], r["path"])

    report["ok"] = not report["problems"]
    return report


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    log = setup_logging()
    report: dict[str, Any] = {"started_at": now_iso(), "ok": False, "project_root": str(PROJECT_ROOT)}

    try:
        cfg = load_config()
    except ConfigError as e:
        log.error("config.yaml yüklenemedi:\n%s", e)
        log.error("Gereken adım: config.yaml içindeki yolları/değerleri düzeltin ve komutu yeniden çalıştırın.")
        return 1

    out_dir = cfg.output.output_root
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / SETUP_CHECK_FILENAME
    report["config_path"] = str(cfg.config_path)
    report["model_key"] = cfg.model.key
    report["common_config_hash"] = cfg.common_config_hash
    report["search_settings_hash"] = cfg.search_settings_hash
    report["run_dir_layout"] = str(cfg.run_dir(cfg.data.arms[0], cfg.train.seeds[0]).relative_to(cfg.project_root))
    log.info("config.yaml yüklendi | common_config_hash=%s | search_settings_hash=%s",
             cfg.common_config_hash, cfg.search_settings_hash)

    stage = "environment"
    try:
        set_seed(cfg.train.seeds[0], cfg.runtime.deterministic)
        report["environment"], device, amp_dtype = check_environment(cfg, log)
        report["resolved_config_path"] = str(write_resolved_config(cfg, out_dir, {"written_by": "scripts/check_setup.py"}))

        stage = "data"
        report["data"], label_map, scans = check_data(cfg, out_dir, log)

        stage = "model"
        report["model"], model = check_model(cfg, len(label_map), device, log)

        stage = "forward"
        report["forward"] = check_forward(cfg, model, label_map, scans, device, amp_dtype, log)

        stage = "leak_check"
        report["leak_check"] = check_leak(cfg, scans, out_dir, log)

        stage = "search"
        report["search"] = check_search(cfg, len(label_map), log)

    except (CheckFailed, ConfigError, DataError, ModelError, RuntimeSetupError) as e:
        report["error"] = {"stage": stage, "type": type(e).__name__, "message": str(e)}
        report["finished_at"] = now_iso()
        write_json(report_path, report)
        log.error("[%s] %s: %s", stage, type(e).__name__, e)
        log.error("Kontrol durduruldu; kısmi rapor: %s", report_path)
        return 1
    except Exception as e:  # noqa: BLE001
        report["error"] = {"stage": stage, "type": type(e).__name__, "message": str(e),
                           "traceback": traceback.format_exc()}
        report["finished_at"] = now_iso()
        write_json(report_path, report)
        log.error("[%s] beklenmeyen hata: %s", stage, traceback.format_exc())
        return 1

    sections = ("environment", "data", "model", "forward", "leak_check", "search")
    report["section_ok"] = {s: bool(report[s].get("ok")) for s in sections}
    report["ok"] = all(report["section_ok"].values())
    report["finished_at"] = now_iso()
    write_json(report_path, report)

    # --- özet --------------------------------------------------------------------
    p = report["model"]["parameters"]
    fwd = report["forward"]["arms"]
    log.info("-" * 78)
    log.info("ÖZET  | sonuç: %s", "BAŞARILI" if report["ok"] else "BAŞARISIZ")
    log.info("timm %s | %s | parametre toplam %s, eğitilebilir %s | sınıflandırıcı: %s",
             report["environment"]["timm"], cfg.model.timm_id, f"{p['total']:,}", f"{p['trainable']:,}",
             report["model"]["classifier_layer"])
    for arm, r in fwd.items():
        log.info("%-9s girdi %s -> çıktı %s | sonlu: %s", arm, r["input_shape"], r["output_shape"], r["output_stats"]["finite"])
    log.info("optuna %s | common_config_hash: %s | search_settings_hash: %s",
             report["search"]["optuna_version"], cfg.common_config_hash, cfg.search_settings_hash)
    if cfg.model.pretrained:
        tr = report["model"]["pretrained_transfer"]
        log.info("ağırlık aktarımı: gövde pretrained ile aynı %s | %s yeniden kuruldu %s",
                 tr["body_identical_to_pretrained"], tr["classifier_layer"], tr["head_reinitialized"])
    if report["leak_check"].get("enabled"):
        log.info("sızıntı taraması: %d çift (eşik %d)", report["leak_check"]["pairs_total"], report["leak_check"]["max_distance"])
    for s in sections:
        probs = report[s].get("problems") or []
        for msg in probs:
            log.warning("[%s] %s", s, msg)
    for msg in report["data"].get("warnings", []):
        log.warning("[data] %s", msg)
    log.info("Rapor: %s", report_path)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
