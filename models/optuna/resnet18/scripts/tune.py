"""Optuna hiperparametre araması:  python scripts/tune.py --step smoke | search | report | final

smoke  : <output_root>/_smoke/optuna altında ayrı bir study ile kısa deneme (smoke bloğu: n_trials, epochs,
         epoch başına en çok max_train_batches / max_val_batches). Denetlenir: her deneme report çağırdı mı,
         hedef değer döndü mü, parametreler modele / optimizer'a / kayba ulaştı mı (ilk deneme), denemelerde ağırlık
         dosyası yazılmadı mı, kuyruktaki ilk yapılandırma startup_params(cfg)[0] mı, depolama kapatılıp yeniden
         açılınca deneme sayısı korunuyor mu (2 + 1 = 3), optuna_work_dir ayarlıysa yedek ve geri yükleme çalışıyor mu.
         Sonuç <output_root>/_smoke/optuna_smoke_summary.json. smoke geçmeden search başlamaz.
search : asıl arama (optuna bloğu). Kaldığı yerden devam eder: önceki oturumdan RUNNING kalan deneme FAIL olur ve
         aynı parametrelerle yeniden kuyruğa alınır; bütçe (COMPLETE + PRUNED = n_trials) doluysa optimize çağrılmaz.
         Her deneme sonunda tek satırlık log ve (optuna_work_dir ayarlıysa) optuna_dir'e atomik yedek. Sonunda report.
report : study'den results/optuna/ raporu (trials.csv, study_summary.json, 08-11 grafikleri). Arama bitmemişse
         rapor kısmi olarak işaretlenir.
final  : arama bütçesi dolmuşsa değere göre ilk optuna.final_top_k COMPLETE deneme (eşitlikte küçük deneme no)
         train.epochs boyunca, train.seeds'teki tek tohumla, erken durdurma kapalı yeniden eğitilir
         (outputs/fold<id>/<kol>/final/rank<k>_trial<NNN>/, best.pt doğrulama macro-F1'e göre, geri yükleme kontrolü
         açık). Bitmiş aday (run_summary.json, hash'ler aynı) atlanır; kesintide aynı komut kalanlardan sürdürür.
         Seçim: tam bütçe doğrulama macro-F1; eşitlikte arama değeri, sonra küçük deneme no. Sonuç
         outputs/fold<id>/final_selection.json ve results/optuna/12_son_egitim_top3.png.

Test bölümü bu betikte hiç okunmaz; test yalnızca scripts/test.py'de, seçilen aday için bir kez yapılır. Bütün ayarlar config.yaml'dan gelir; komut satırı yalnızca adımı seçer.

Not: Windows'ta DataLoader işçileri (spawn) bu dosyayı yeniden içe aktarır. Ağır kütüphaneler (timm, optuna,
scikit-learn) bu yüzden modül düzeyinde değil, fonksiyon içinde içe aktarılır.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import shutil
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
SMOKE_OPTUNA_DIRNAME = "optuna"
SMOKE_SUMMARY_FILENAME = "optuna_smoke_summary.json"
SMOKE_FIRST_PHASE_TRIALS = 2  # depolama yeniden açma denetimi: önce 2 deneme, kapat, aç, kalanlar
STARTUP_CONFIGS_IN_SUMMARY = 3
SEARCH_SPLITS = ("train", "val")  # test burada yok


# ---------------------------------------------------------------------------
# Ortak hazırlık
# ---------------------------------------------------------------------------


def prepare_data(cfg: Config, log) -> tuple[dict[str, int], SplitScan, SplitScan]:
    """Etiket eşlemesi (original/train) ve yalnızca train/val taramaları (tek kol)."""
    from src.data import LABEL_MAP_FILENAME, DataError, ensure_label_map, scan_split

    if len(cfg.data.arms) != 1:
        raise DataError(f"Arama tek kolda yapılır; data.arms={list(cfg.data.arms)}")
    arm = cfg.data.arms[0]
    out_dir = cfg.output.output_root
    out_dir.mkdir(parents=True, exist_ok=True)
    label_map, created = ensure_label_map(cfg.data.split_dir("original", "train"), out_dir / LABEL_MAP_FILENAME)
    log.info("Etiket eşlemesi: %d sınıf (%s)", len(label_map), "yeni yazıldı" if created else "mevcut dosyayla aynı")
    scans = {}
    for split in SEARCH_SPLITS:
        scan = scan_split(cfg.data.split_dir(arm, split), label_map)
        if scan.total == 0:
            raise DataError(f"{arm}/{split}: hiç görüntü yok ({scan.split_dir})")
        scans[split] = scan
        log.info("%-9s %-5s %6d görüntü", arm, split, scan.total)
    return label_map, scans["train"], scans["val"]


def search_paths(cfg: Config):
    from src.search import storage_paths, study_name

    return storage_paths(study_name(cfg), cfg.output.optuna_dir, cfg.output.optuna_work_dir)


def smoke_paths(cfg: Config):
    from src.search import storage_paths, study_name

    persist = cfg.output.output_root / SMOKE_DIRNAME / SMOKE_OPTUNA_DIRNAME
    work = cfg.output.optuna_work_dir / SMOKE_DIRNAME if cfg.output.optuna_work_dir is not None else None
    return storage_paths(study_name(cfg), persist, work)


def _remove_own_dir(path: Path, root: Path) -> None:
    """Yalnızca kendi ürettiğimiz smoke klasörünü siler (root altında olmalı)."""
    path, root = path.resolve(), root.resolve()
    if path.exists():
        if root not in path.parents:
            raise RuntimeError(f"{path} {root} altında değil; silinmedi")
        shutil.rmtree(path)


# ---------------------------------------------------------------------------
# smoke
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def capture_training_objects(store: dict[str, Any]):
    """Smoke denetimi: run_training'in kurduğu model/optimizer'ı ve eğitim kaybındaki label_smoothing'i yakalar."""
    import torch.nn.functional as F

    import src.engine as engine

    orig_model, orig_opt, orig_ce = engine.build_model, engine.build_optimizer, F.cross_entropy

    def build_model(c, n, pretrained=None):
        m = orig_model(c, n, pretrained=pretrained)
        if store.get("active", True):
            store["model"] = m
        return m

    def build_optimizer(c, m):
        o = orig_opt(c, m)
        if store.get("active", True):
            store["optimizer"] = o
        return o

    def cross_entropy(*a, **k):
        if store.get("active", True):
            store.setdefault("label_smoothing_calls", []).append(float(k.get("label_smoothing", 0.0)))
        return orig_ce(*a, **k)

    engine.build_model, engine.build_optimizer, F.cross_entropy = build_model, build_optimizer, cross_entropy
    try:
        yield store
    finally:
        engine.build_model, engine.build_optimizer, F.cross_entropy = orig_model, orig_opt, orig_ce


def _params_reached(trial_params: dict[str, float], store: dict[str, Any]) -> dict[str, Any]:
    """İlk denemede: optimizer lr/weight_decay, modeldeki en büyük DropPath drop_prob, eğitim kaybı label_smoothing."""
    from timm.layers import DropPath

    opt, model = store["optimizer"], store["model"]
    initial_lr = [float(g.get("initial_lr", g["lr"])) for g in opt.param_groups]
    wds = [float(g["weight_decay"]) for g in opt.param_groups]
    drop_probs = [float(m.drop_prob or 0.0) for m in model.modules() if isinstance(m, DropPath)]
    max_dp = max(drop_probs) if drop_probs else 0.0
    ls_train = store.get("label_smoothing_calls", [])
    p = trial_params
    checks = {
        "lr": all(math.isclose(x, p["lr"], rel_tol=1e-12) for x in initial_lr),
        "weight_decay": math.isclose(wds[0], p["weight_decay"], rel_tol=1e-12) and all(w == 0.0 for w in wds[1:]),
        "drop_path_rate": math.isclose(max_dp, p["drop_path_rate"], rel_tol=1e-6, abs_tol=1e-12),
        "label_smoothing": bool(ls_train) and math.isclose(ls_train[0], p["label_smoothing"], rel_tol=1e-12),
    }
    return {"trial_params": p, "optimizer_initial_lr": initial_lr, "optimizer_weight_decay": wds,
            "model_max_drop_prob": max_dp, "drop_path_modules": len(drop_probs),
            "first_train_loss_label_smoothing": ls_train[0] if ls_train else None,
            "checks": checks, "ok": all(checks.values())}


def step_smoke(cfg: Config, device: torch.device, amp_dtype, log) -> int:
    import optuna
    from optuna.trial import TrialState

    from src.search import (FINISHED_STATES, TRIAL_FILES, TRIALS_DIRNAME, WEIGHT_SUFFIXES, BackupCallback,
                            TrialLogger, backup_now, close_storage, count_finished, fail_stale_trials_and_wait,
                            make_objective, max_trials_callback, open_or_create_study, open_storage,
                            restore_if_needed, sqlite_backup, sqlite_trial_count, startup_params, study_name)
    from src.utils import now_iso, write_json

    label_map, train_scan, val_scan = prepare_data(cfg, log)
    smoke_root = cfg.output.output_root / SMOKE_DIRNAME
    paths = smoke_paths(cfg)
    _remove_own_dir(paths.persist_dir, cfg.output.output_root)  # her smoke temiz başlar (yalnızca kendi çıktısı)
    if paths.backup_db is not None:
        _remove_own_dir(paths.work_db.parent, cfg.output.optuna_work_dir)
    trials_root = paths.persist_dir / TRIALS_DIRNAME
    n_total = cfg.smoke.n_trials
    n_first = min(SMOKE_FIRST_PHASE_TRIALS, n_total)
    name = study_name(cfg)
    startup = startup_params(cfg)
    summary: dict[str, Any] = {
        "ok": False, "common_config_hash": cfg.common_config_hash, "search_settings_hash": cfg.search_settings_hash,
        "study_name": name, "work_db": str(paths.work_db),
        "backup_db": str(paths.backup_db) if paths.backup_db else None,
        "smoke": {"n_trials": n_total, "epochs": cfg.smoke.epochs, "max_train_batches": cfg.smoke.max_train_batches,
                  "max_val_batches": cfg.smoke.max_val_batches},
        "startup_params_first": startup[:STARTUP_CONFIGS_IN_SUMMARY],
        "checks": {}, "problems": [],
    }
    log.info("=== smoke: study %s | %d deneme x %d epoch (en çok %d/%d batch) -> %s", name, n_total, cfg.smoke.epochs,
             cfg.smoke.max_train_batches, cfg.smoke.max_val_batches, paths.persist_dir)

    store: dict[str, Any] = {}
    reached: dict[str, Any] = {}

    def epoch_hook(trial, epoch, metrics):  # noqa: ARG001
        if trial.number == 0 and epoch == 1 and not reached:
            reached.update(_params_reached(trial.params, store))
            store.clear()
            store["active"] = False  # yalnızca ilk deneme denetlenir; model başvurusu bellekte tutulmasın

    objective = make_objective(cfg, label_map=label_map, train_scan=train_scan, val_scan=val_scan,
                               trials_root=trials_root, device=device, amp_dtype=amp_dtype, log=log,
                               run_epochs=cfg.smoke.epochs, max_train_batches=cfg.smoke.max_train_batches,
                               max_val_batches=cfg.smoke.max_val_batches, epoch_hook=epoch_hook)
    sessions: list[dict[str, Any]] = []
    for phase, target in (("ilk", n_first), ("yeniden açılış", n_total)):
        restore_if_needed(paths, log)
        storage = open_storage(paths)
        try:
            study, info = open_or_create_study(cfg, storage, name, log)
            fail_stale_trials_and_wait(study, log)
            before = count_finished(study)
            log.info("smoke (%s): sayılan deneme %d -> hedef %d | TPE tohumu %d", phase, before, target,
                     info["sampler_seed"])
            with capture_training_objects(store):
                study.optimize(objective, callbacks=[BackupCallback(paths, log), TrialLogger(log, target),
                                                     max_trials_callback(target)], gc_after_trial=True)
            sessions.append({"phase": phase, "finished_before": before, "finished_after": count_finished(study),
                             **info})
        finally:
            backup_now(paths, log)
            close_storage(storage)
            storage = None

    # --- denetimler ---------------------------------------------------------------------
    storage = open_storage(paths)
    try:
        study = optuna.load_study(study_name=name, storage=storage)
        trials = sorted(study.get_trials(deepcopy=False, states=FINISHED_STATES), key=lambda t: t.number)
        checks: dict[str, Any] = {}
        checks["every_trial_reported"] = bool(trials) and all(
            len(t.intermediate_values) == t.user_attrs.get("epochs_run") and t.intermediate_values for t in trials)
        complete = [t for t in trials if t.state == TrialState.COMPLETE]
        checks["objective_returned_value"] = bool(complete) and all(
            t.value is not None and math.isclose(t.value, max(t.intermediate_values.values()), abs_tol=1e-12)
            for t in complete)
        checks["params_reached_model_optimizer_loss"] = bool(reached.get("ok"))
        weight_files = [str(p) for p in trials_root.rglob("*") if p.suffix.lower() in WEIGHT_SUFFIXES]
        other_files = [str(p) for p in trials_root.rglob("*") if p.is_file() and p.name not in TRIAL_FILES]
        checks["no_weight_files_in_trials"] = not weight_files and not other_files
        checks["first_trial_is_startup_0"] = bool(trials) and trials[0].number == 0 and trials[0].params == startup[0]
        checks["first_trials_match_startup"] = all(t.params == startup[t.number] for t in trials
                                                   if t.number < len(startup))
        checks["storage_reopen_preserves_count"] = (
            len(sessions) == 2 and sessions[0]["finished_after"] == n_first
            and sessions[1]["finished_before"] == n_first and count_finished(study) == n_total)
        checks["sampler_seeds_recorded"] = len(study.user_attrs.get("sampler_seeds") or []) == 2
        backup_report: dict[str, Any] = {"enabled": paths.backup_db is not None}
        if paths.backup_db is not None:
            n_work = sqlite_trial_count(paths.work_db)
            n_backup = sqlite_trial_count(paths.backup_db) if paths.backup_db.exists() else -1
            restored = paths.work_db.with_name(paths.work_db.stem + "_restore_test.db")
            sqlite_backup(paths.backup_db, restored)
            from src.search import StoragePaths

            rst = open_storage(StoragePaths(work_db=restored, backup_db=None, persist_dir=paths.persist_dir))
            try:
                n_restored = count_finished(optuna.load_study(study_name=name, storage=rst))
            finally:
                close_storage(rst)
            restored.unlink()
            backup_report.update(work_trials=n_work, backup_trials=n_backup, restored_finished=n_restored)
            checks["backup_up_to_date"] = n_backup == n_work
            checks["restore_from_backup"] = n_restored == n_total
        else:
            backup_report["note"] = "output.optuna_work_dir null; çalışma dosyası doğrudan kalıcı klasörde"
        summary["trials"] = [{"number": t.number, "state": t.state.name, "params": t.params, "value": t.value,
                              "intermediate_values": dict(t.intermediate_values),
                              "best_epoch": t.user_attrs.get("best_epoch"), "seconds": t.user_attrs.get("seconds")}
                             for t in trials]
        summary["sampler_seeds"] = study.user_attrs.get("sampler_seeds")
    finally:
        close_storage(storage)

    summary["checks"] = checks
    summary["params_reached"] = reached
    summary["sessions"] = sessions
    summary["backup"] = backup_report
    summary["weight_files_found"] = weight_files
    summary["unexpected_trial_files"] = other_files
    summary["problems"] = [f"{k} başarısız" for k, v in checks.items() if not v]
    summary["ok"] = not summary["problems"]
    summary["finished_at"] = now_iso()
    path = write_json(smoke_root / SMOKE_SUMMARY_FILENAME, summary)
    for k, v in checks.items():
        log.info("  [%s] %s", "OK" if v else "HATA", k)
    log.info("smoke %s -> %s", "GEÇTİ" if summary["ok"] else "BAŞARISIZ", path)
    return 0 if summary["ok"] else 1


def require_smoke_passed(cfg: Config) -> None:
    from src.utils import RuntimeSetupError, read_json

    path = cfg.output.output_root / SMOKE_DIRNAME / SMOKE_SUMMARY_FILENAME
    if not path.exists():
        raise RuntimeSetupError(f"smoke geçmeden arama başlamaz: {path} yok. Önce: python scripts/tune.py --step smoke")
    s = read_json(path)
    if not s.get("ok"):
        raise RuntimeSetupError(f"Son smoke başarısız ({path}); sorunları giderip smoke'u yeniden çalıştırın.")
    for key in ("common_config_hash", "search_settings_hash"):
        if s.get(key) != getattr(cfg, key):
            raise RuntimeSetupError(
                f"config.yaml son smoke'tan beri değişti ({key}: smoke {s.get(key)}, şimdi {getattr(cfg, key)}). "
                "smoke'u yeniden çalıştırın."
            )


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


def step_search(cfg: Config, device: torch.device, amp_dtype, log) -> int:
    import torch

    from src.search import (TRIALS_DIRNAME, BackupCallback, TrialLogger, backup_now, close_storage, count_finished,
                            fail_stale_trials_and_wait, format_params, make_objective, max_trials_callback,
                            open_or_create_study, open_storage, requeue_unretried_failures, restore_if_needed)

    require_smoke_passed(cfg)
    label_map, train_scan, val_scan = prepare_data(cfg, log)
    paths = search_paths(cfg)
    budget = cfg.optuna.n_trials
    restore_if_needed(paths, log)
    storage = open_storage(paths)
    try:
        study, info = open_or_create_study(cfg, storage, paths.work_db.stem, log)
        backup_now(paths, log)
        fail_stale_trials_and_wait(study, log)
        requeue_unretried_failures(study, log)
        backup_now(paths, log)
        done = count_finished(study)
        log.info("Study %s | sayılan deneme %d/%d | TPE tohumu %d (depolamadaki deneme %d) | dosya %s%s",
                 study.study_name, done, budget, info["sampler_seed"], info["n_existing"], paths.work_db,
                 f" | yedek {paths.backup_db}" if paths.backup_db else "")
        if done >= budget:
            log.info("Bütçe dolu (%d/%d); optimize çağrılmıyor.", done, budget)
        else:
            objective = make_objective(cfg, label_map=label_map, train_scan=train_scan, val_scan=val_scan,
                                       trials_root=paths.persist_dir / TRIALS_DIRNAME, device=device,
                                       amp_dtype=amp_dtype, log=log)
            try:
                study.optimize(objective, callbacks=[BackupCallback(paths, log), TrialLogger(log, budget),
                                                     max_trials_callback(budget)], gc_after_trial=True)
            except torch.cuda.OutOfMemoryError as e:
                failed = [t for t in study.get_trials(deepcopy=False) if t.state.name == "FAIL"]
                last = failed[-1] if failed else None
                log.error("CUDA bellek yetmezliği%s: %s", f" (deneme {last.number}: {format_params(last.params)})"
                          if last else "", e)
                log.error("Deneme FAIL oldu, arama durdu. Batch boyutu, çözünürlük veya öğrenme oranı kendiliğinden "
                          "değiştirilmedi; karar kullanıcıya ait. Aynı komut aramayı kaldığı yerden sürdürür "
                          "(FAIL deneme aynı parametrelerle yeniden kuyruğa alınır).")
                return 1
        log.info("Arama: sayılan deneme %d/%d", count_finished(study), budget)
    finally:
        backup_now(paths, log)
        close_storage(storage)
    return step_report(cfg, log)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def step_report(cfg: Config, log) -> int:
    from src.optuna_report import OPTUNA_RESULTS_DIRNAME, write_optuna_report
    from src.search import close_storage, open_or_create_study, open_storage, restore_if_needed

    paths = search_paths(cfg)
    restore_if_needed(paths, log)
    if not paths.work_db.exists():
        from src.search import SearchError

        raise SearchError(f"Study dosyası yok: {paths.work_db}. Önce: python scripts/tune.py --step search")
    storage = open_storage(paths)
    try:
        study, _ = open_or_create_study(cfg, storage, paths.work_db.stem, log, create=False, record_session=False)
        s = write_optuna_report(study, cfg, cfg.output.results_root / OPTUNA_RESULTS_DIRNAME,
                                storage_file=paths.backup_db or paths.work_db, log=log)
    finally:
        close_storage(storage)
    if s["partial"]:
        log.warning("%s", s["partial_note"])
    return 0


# ---------------------------------------------------------------------------
# final
# ---------------------------------------------------------------------------

FINAL_RUN_FILES = ("best.pt", "last.pt", "run_summary.json", "train_log.csv", "resolved_config.yaml")


def _finished_final_summary(run_dir: Path, cfg: Config, overrides: dict[str, Any]) -> dict[str, Any] | None:
    """Aday daha önce bitmişse run_summary'si (hash'ler ve uygulanan parametreler aynı, best.pt var); değilse None."""
    from src.engine import BEST_CKPT_FILENAME, RUN_SUMMARY_FILENAME
    from src.utils import read_json

    path = run_dir / RUN_SUMMARY_FILENAME
    if not path.exists():
        return None
    rs = read_json(path)
    same = (rs.get("status") == "completed" and rs.get("step") == "final"
            and rs.get("common_config_hash") == cfg.common_config_hash
            and rs.get("search_settings_hash") == cfg.search_settings_hash
            and rs.get("train_overrides") == overrides and (run_dir / BEST_CKPT_FILENAME).exists())
    return rs if same else None


def _final_problems(rs: dict[str, Any], run_dir: Path, cfg: Config) -> list[str]:
    """Her aday için zorunlu denetimler: tam bütçe koşuldu, erken durmadı, best_epoch train_log ile tutarlı."""
    from src.engine import BEST_CKPT_FILENAME, TRAIN_LOG_FILENAME
    from src.optuna_report import first_best_epoch
    from src.report import read_train_log

    problems = []
    if rs.get("early_stopped") is not False:
        problems.append(f"early_stopped={rs.get('early_stopped')!r} (false olmalı)")
    if rs.get("epochs_run") != cfg.train.epochs:
        problems.append(f"epochs_run={rs.get('epochs_run')} (train.epochs={cfg.train.epochs} olmalı)")
    if not (run_dir / BEST_CKPT_FILENAME).exists():
        problems.append("best.pt yok")
    if not (rs.get("restore_check") or {}).get("checked"):
        problems.append("best.pt geri yükleme kontrolü yapılmadı")
    log_best = first_best_epoch(read_train_log(run_dir / TRAIN_LOG_FILENAME))
    if rs.get("best_epoch") != log_best:
        problems.append(f"best_epoch={rs.get('best_epoch')} ama train_log.csv'de en yüksek val_macro_f1 ilk kez "
                        f"epoch {log_best}'te")
    return problems


def step_final(cfg: Config, device: torch.device, amp_dtype, log) -> int:
    import torch

    from src.config import SEARCH_PARAMS, override_train
    from src.engine import TrainingUnstable, run_training
    from src.optuna_report import (FIG_FINAL, FINAL_SELECTION_SCHEMA, OPTUNA_RESULTS_DIRNAME, SELECTION_RULE,
                                   final_run_dir, final_selection_path, select_final, top_complete,
                                   write_final_figure)
    from src.search import (SearchError, close_storage, count_finished, format_params, open_or_create_study,
                            open_storage, restore_if_needed)
    from src.utils import RuntimeSetupError, now_iso, write_json

    if len(cfg.train.seeds) != 1:
        raise RuntimeSetupError(f"Son eğitim tek tohumla yapılır; train.seeds={list(cfg.train.seeds)}")
    if not cfg.output.save_best:
        raise RuntimeSetupError("output.save_best false: son eğitim best.pt olmadan yapılamaz (test bu dosyayı kullanır)")
    seed = cfg.train.seeds[0]

    # --- arama bitti mi, hash'ler aynı mı (open_or_create_study kimliği denetler) -------------
    paths = search_paths(cfg)
    restore_if_needed(paths, log)
    if not paths.work_db.exists():
        raise SearchError(f"Study dosyası yok: {paths.work_db}. Önce: python scripts/tune.py --step search")
    storage = open_storage(paths)
    try:
        study, _ = open_or_create_study(cfg, storage, paths.work_db.stem, log, create=False, record_session=False)
        done, budget = count_finished(study), cfg.optuna.n_trials
        if done < budget:
            raise RuntimeSetupError(f"Arama bitmedi ({done}/{budget} deneme sayıldı); son eğitim başlamaz. "
                                    "Önce: python scripts/tune.py --step search")
        trials = study.get_trials(deepcopy=True)
        name = study.study_name
    finally:
        close_storage(storage)

    k = cfg.optuna.final_top_k
    top = top_complete(trials, k)
    if not top:
        raise RuntimeSetupError("Hiç COMPLETE deneme yok; son eğitim yapılamaz.")
    if len(top) < k:
        log.warning("Yalnızca %d COMPLETE deneme var (final_top_k=%d); olanlarla devam ediliyor.", len(top), k)

    label_map, train_scan, val_scan = prepare_data(cfg, log)
    arm = cfg.data.arms[0]
    log.info("=== final: %d aday x %d epoch | tohum %d | erken durdurma kapalı | study %s", len(top),
             cfg.train.epochs, seed, name)
    candidates: list[dict[str, Any]] = []
    for rank, t in enumerate(top, 1):
        params = {p: float(t.params[p]) for p in SEARCH_PARAMS}
        ccfg = override_train(cfg, **params)
        run_dir = final_run_dir(cfg, arm, rank, t.number)
        rs = _finished_final_summary(run_dir, cfg, dict(ccfg.train_overrides))
        resumed = rs is not None
        if resumed:
            log.info("[final %d/%d] deneme #%d zaten bitmiş (run_summary.json, hash'ler aynı); atlanıyor -> %s",
                     rank, len(top), t.number, run_dir)
        else:
            for fname in FINAL_RUN_FILES:  # yarım kalmış önceki koşunun dosyaları (yalnızca bilinen adlar)
                (run_dir / fname).unlink(missing_ok=True)
            log.info("[final %d/%d] deneme #%d | %s | arama değeri %.4f (epoch %s) -> %s", rank, len(top), t.number,
                     format_params(params), t.value, t.user_attrs.get("best_epoch"), run_dir)
            try:
                rs = run_training(ccfg, arm, seed, label_map, train_scan, val_scan, run_dir, device, amp_dtype, log,
                                  epochs=cfg.train.epochs, step_name="final")
            except torch.cuda.OutOfMemoryError as e:
                log.error("CUDA bellek yetmezliği (aday #%d): %s", t.number, e)
                log.error("Son eğitim durdu. Batch boyutu, çözünürlük veya öğrenme oranı kendiliğinden değiştirilmedi; "
                          "karar kullanıcıya ait. Aynı komut bitmiş adayları atlayarak sürdürür.")
                return 1
            except TrainingUnstable as e:
                log.error("Aday #%d kararsız (sonlu olmayan kayıp): %s. Hiçbir ayar değiştirilmedi; son eğitim durdu.",
                          t.number, e)
                return 1
        problems = _final_problems(rs, run_dir, cfg)
        if problems:
            raise RuntimeSetupError(f"Aday #{t.number} ({run_dir}): " + "; ".join(problems))
        for flag in rs.get("flags", []):
            log.warning("[final %d/%d] deneme #%d: %s", rank, len(top), t.number, flag)
        candidates.append({
            "rank": rank, "trial": t.number, "params": params, "search_value": float(t.value),
            "search_best_epoch": t.user_attrs.get("best_epoch"), "full_val_macro_f1": float(rs["val_macro_f1"]),
            "best_epoch": rs["best_epoch"], "epochs_run": rs["epochs_run"], "early_stopped": rs["early_stopped"],
            "seconds": rs["total_seconds"], "restore_match": (rs.get("restore_check") or {}).get("match"),
            "flags": rs.get("flags", []), "resumed": resumed, "run_dir": str(run_dir),
        })
        log.info("[final %d/%d] deneme #%d | tam bütçe val mF1 %.4f (epoch %d) | arama %.4f | %.0fs", rank, len(top),
                 t.number, rs["val_macro_f1"], rs["best_epoch"], t.value, rs["total_seconds"])

    selected = select_final(candidates)
    selection = {
        "schema": FINAL_SELECTION_SCHEMA, "complete": True, "model_key": cfg.model.key, "timm_id": cfg.model.timm_id,
        "fold_id": cfg.data.fold_id, "arm": arm, "seed": seed, "study_name": name,
        "common_config_hash": cfg.common_config_hash, "search_settings_hash": cfg.search_settings_hash,
        "train_epochs": cfg.train.epochs, "trial_epochs": cfg.optuna.trial_epochs, "final_top_k": k,
        "n_candidates": len(candidates), "rule": SELECTION_RULE, "test_set_used": False,
        "selected": selected, "candidates": candidates, "finished_at": now_iso(),
    }
    path = write_json(final_selection_path(cfg), selection)
    fig = write_final_figure(
        candidates, selected["trial"],
        f"Son eğitim · {cfg.model.key} ({cfg.model.timm_id}) · ilk {len(candidates)} deneme x {cfg.train.epochs} "
        f"epoch · seçilen #{selected['trial']}",
        cfg.output.results_root / OPTUNA_RESULTS_DIRNAME / FIG_FINAL)
    log.info("-" * 78)
    for c in candidates:
        log.info("%s %d. #%d | tam bütçe %.4f | arama %.4f | best_epoch %d | %s", "*" if c is selected else " ",
                 c["rank"], c["trial"], c["full_val_macro_f1"], c["search_value"], c["best_epoch"],
                 format_params(c["params"]))
    log.info("Seçilen: deneme #%d (%s) -> %s", selected["trial"], SELECTION_RULE, path)
    log.info("Grafik -> %s", fig)
    log.info("Sonraki adım: python scripts/test.py")
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", required=True, choices=("smoke", "search", "report", "final"), help="çalıştırılacak adım")
    args = parser.parse_args()

    from src.config import ConfigError, load_config
    from src.data import DataError
    from src.model import ModelError
    from src.utils import RuntimeSetupError, resolve_amp_dtype, resolve_device, setup_logging

    log = setup_logging()
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)  # deneme başına satırı TrialLogger yazar (tekrar olmasın)
    try:
        cfg = load_config()
    except ConfigError as e:
        log.error("config.yaml yüklenemedi:\n%s", e)
        return 1
    log.info("config.yaml yüklendi | step=%s | common_config_hash=%s | search_settings_hash=%s",
             args.step, cfg.common_config_hash, cfg.search_settings_hash)
    from src.search import SearchError

    try:
        if args.step == "report":
            return step_report(cfg, log)
        device = resolve_device(cfg.runtime.device)
        amp_dtype = resolve_amp_dtype(cfg.train.amp_dtype, device)  # bf16 desteklenmiyorsa hata, geri düşüş yok
        if args.step == "smoke":
            return step_smoke(cfg, device, amp_dtype, log)
        if args.step == "final":
            return step_final(cfg, device, amp_dtype, log)
        return step_search(cfg, device, amp_dtype, log)
    except (ConfigError, DataError, ModelError, RuntimeSetupError, SearchError) as e:
        log.error("%s: %s", type(e).__name__, e)
        return 1
    except Exception:  # noqa: BLE001
        log.error("beklenmeyen hata:\n%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
