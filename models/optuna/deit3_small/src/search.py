"""Optuna araması: arama uzayı, sampler/pruner, objective, depolama (SQLite) ve kaldığı yerden devam.

Üç model klasöründe birebir aynıdır (paylaşılan dosya); modele özgü hiçbir şey içermez. Bütün ayarlar
config.yaml -> optuna bloğundan okunur.

  * suggest sırası kodda sabittir (src.config.SEARCH_PARAMS): lr, weight_decay, label_smoothing, drop_path_rate.
  * İlk sampler.n_startup_trials yapılandırma RandomSampler(seed=sampler.seed) ile bellekte geçici bir study'de
    üretilir (startup_params) ve study ilk oluşturulurken study.enqueue_trial ile kuyruğa alınır. Kuyruk
    depolamada saklandığı için oturum kopsa bile ilk denemeler değişmez.
  * Sonrası TPESampler(seed = sampler.seed + depolamadaki deneme sayısı, multivariate, n_startup_trials).
    Kullanılan tohum study.user_attrs["sampler_seeds"] listesine oturum oturum eklenir.
  * PatientPruner(MedianPruner(n_startup_trials, n_warmup_steps), patience).
  * Hedef: deneme içindeki en iyi doğrulama macro-F1'i. Her epoch sonunda o ana kadarki en iyi değer
    trial.report(değer, step=epoch) ile bildirilir. Test seti bu modülde hiç kullanılmaz.
  * Depolama: RDBStorage("sqlite:///<çalışma klasörü>/<study adı>.db") + heartbeat + bayat denemeyi yeniden
    kuyruğa alan geri çağırma (optuna 4.9: RetryHeartbeatStaleTrialCallback; eski adı RetryFailedTrialCallback,
    4.9'da kullanımdan kaldırıldı, davranış aynı).
    optuna_work_dir verilmişse çalışma dosyası orada tutulur ve her denemeden sonra sqlite3 yedekleme API'siyle
    optuna_dir'e atomik olarak yedeklenir (Colab: /content -> Drive). SQLite doğrudan Drive üzerinde açılmaz.
"""

from __future__ import annotations

import gc
import math
import os
import sqlite3
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import optuna
import torch
from optuna.trial import FrozenTrial, TrialState

from .config import SEARCH_PARAMS, Config, override_train
from .engine import RUN_SUMMARY_FILENAME, TrainingUnstable, run_training
from .utils import environment_summary, now_iso, write_json

# Depolama altyapısı (arama ayarı değildir; üç modelde aynı).
HEARTBEAT_INTERVAL_S = 60          # RUNNING denemenin canlılık kaydı aralığı
GRACE_PERIOD_S = 120               # bu süre kalp atışı gelmeyen RUNNING deneme FAIL sayılır (bayat)
MAX_RETRY = 3                      # FAIL olan bir yapılandırma en çok bu kadar yeniden kuyruğa alınır
STALE_POLL_S = 10                  # bayat deneme beklenirken yoklama aralığı
TRIALS_DIRNAME = "trials"
TRIAL_FILES = ("train_log.csv", "run_summary.json", "resolved_config.yaml")  # denemede yazılan tek dosyalar
WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".bin")
# Var olan study açılırken config ile birebir uyuşması gereken study.user_attrs anahtarları.
STUDY_IDENTITY_KEYS = ("model_key", "timm_id", "common_config_hash", "search_settings_hash")
FINISHED_STATES = (TrialState.COMPLETE, TrialState.PRUNED)  # bütçeden sayılan durumlar


class SearchError(RuntimeError):
    """Arama başlatılamadı veya güvenle sürdürülemez (karar kullanıcıya ait)."""


# ---------------------------------------------------------------------------
# Arama uzayı
# ---------------------------------------------------------------------------


def study_name(cfg: Config) -> str:
    return f"{cfg.model.key}_{cfg.search_settings_hash[:8]}"


def suggest_params(trial: optuna.trial.BaseTrial, cfg: Config) -> dict[str, float]:
    """Arama uzayındaki dört değeri sabit sırayla önerir: {ad: değer}."""
    params: dict[str, float] = {}
    for name in SEARCH_PARAMS:
        r = cfg.optuna.search_space[name]
        params[name] = trial.suggest_float(name, r.low, r.high, log=r.log)
    return params


def startup_params(cfg: Config, n: int | None = None) -> list[dict[str, float]]:
    """RandomSampler(seed=sampler.seed) ile üretilen ilk n yapılandırma (varsayılan: sampler.n_startup_trials).

    Bellekte geçici bir study kullanılır; dosya yazılmaz. Aynı config her çağrıda (ve üç modelde) aynı listeyi verir.
    """
    count = cfg.optuna.sampler.n_startup_trials if n is None else int(n)
    if count < 0:
        raise ValueError(f"n >= 0 olmalı, {count} bulundu")
    previous = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # geçici study için "study oluşturuldu" logu basılmasın
    try:
        study = optuna.create_study(direction=cfg.optuna.direction,
                                    sampler=optuna.samplers.RandomSampler(seed=cfg.optuna.sampler.seed))
        configs: list[dict[str, float]] = []
        for _ in range(count):
            trial = study.ask()
            configs.append(suggest_params(trial, cfg))
            study.tell(trial, state=TrialState.FAIL)  # yalnızca üretim; değer yok
    finally:
        optuna.logging.set_verbosity(previous)
    return configs


def search_space_table(cfg: Config) -> list[dict[str, Any]]:
    """Arama uzayının suggest sırasındaki tablo biçimi (rapor ve log için)."""
    ss = cfg.optuna.search_space
    return [{"order": i, "name": name, "low": ss[name].low, "high": ss[name].high,
             "scale": "log" if ss[name].log else "linear"} for i, name in enumerate(SEARCH_PARAMS, 1)]


def make_sampler(cfg: Config, n_existing: int) -> optuna.samplers.TPESampler:
    """TPESampler(seed = sampler.seed + depolamadaki deneme sayısı)."""
    if cfg.optuna.sampler.name != "tpe":
        raise SearchError(f"Desteklenmeyen optuna.sampler.name: {cfg.optuna.sampler.name!r}")
    s = cfg.optuna.sampler
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)  # multivariate deneysel uyarısı
        return optuna.samplers.TPESampler(seed=s.seed + int(n_existing), multivariate=s.multivariate,
                                          n_startup_trials=s.n_startup_trials)


def make_pruner(cfg: Config) -> optuna.pruners.BasePruner:
    p = cfg.optuna.pruner
    if p.name != "patient_median":
        raise SearchError(f"Desteklenmeyen optuna.pruner.name: {p.name!r}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        return optuna.pruners.PatientPruner(
            optuna.pruners.MedianPruner(n_startup_trials=p.n_startup_trials, n_warmup_steps=p.n_warmup_steps),
            patience=p.patience,
        )


# ---------------------------------------------------------------------------
# Depolama: SQLite çalışma dosyası + atomik yedek
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoragePaths:
    work_db: Path              # optuna'nın açtığı SQLite dosyası
    backup_db: Path | None     # None -> yedek yok (çalışma dosyası zaten kalıcı klasörde)
    persist_dir: Path          # kalıcı klasör (optuna_dir); deneme klasörleri de burada

    @property
    def url(self) -> str:
        return "sqlite:///" + self.work_db.resolve().as_posix()


def storage_paths(name: str, persist_dir: Path, work_dir: Path | None) -> StoragePaths:
    """work_dir None -> dosya doğrudan persist_dir'de; değilse work_dir'de, yedeği persist_dir'de."""
    if work_dir is None:
        return StoragePaths(work_db=persist_dir / f"{name}.db", backup_db=None, persist_dir=persist_dir)
    return StoragePaths(work_db=work_dir / f"{name}.db", backup_db=persist_dir / f"{name}.db", persist_dir=persist_dir)


def sqlite_backup(src: Path, dst: Path) -> Path:
    """src'yi sqlite3 yedekleme API'siyle (Connection.backup) geçici dosyaya kopyalar, dst'nin yerine atomik koyar."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    if tmp.exists():
        tmp.unlink()
    src_conn = sqlite3.connect(f"file:{src.resolve().as_posix()}?mode=ro", uri=True)
    try:
        dst_conn = sqlite3.connect(str(tmp))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()
    os.replace(tmp, dst)
    return dst


def sqlite_trial_count(path: Path) -> int:
    """Bir study dosyasındaki deneme sayısı (yalnızca okuma; yedek denetimi için)."""
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0])
    finally:
        conn.close()


def restore_if_needed(paths: StoragePaths, log) -> bool:
    """Çalışma dosyası yoksa ve yedek varsa yedekten geri yükler. True -> geri yüklendi."""
    if paths.backup_db is None:
        return False
    if paths.work_db.exists():
        log.info("Çalışma dosyası mevcut, o kullanılıyor: %s", paths.work_db)
        return False
    if not paths.backup_db.exists():
        return False
    sqlite_backup(paths.backup_db, paths.work_db)
    log.info("Çalışma dosyası yedekten geri yüklendi: %s -> %s (%d deneme)", paths.backup_db, paths.work_db,
             sqlite_trial_count(paths.work_db))
    return True


def backup_now(paths: StoragePaths, log=None) -> None:
    if paths.backup_db is None or not paths.work_db.exists():
        return
    sqlite_backup(paths.work_db, paths.backup_db)
    if log is not None:
        log.debug("Yedek güncellendi: %s", paths.backup_db)


def open_storage(paths: StoragePaths) -> optuna.storages.RDBStorage:
    paths.work_db.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)  # heartbeat / retry deneysel uyarısı
        return optuna.storages.RDBStorage(
            paths.url,
            heartbeat_interval=HEARTBEAT_INTERVAL_S,
            grace_period=GRACE_PERIOD_S,
            heartbeat_stale_trial_callback=_retry_callback(),
        )


def _retry_callback():
    """FAIL olan denemeyi aynı parametrelerle WAITING olarak yeniden ekler (system_attrs: failed_trial, retry_history)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        return optuna.storages.RetryHeartbeatStaleTrialCallback(max_retry=MAX_RETRY)


def close_storage(storage: optuna.storages.RDBStorage | None) -> None:
    """Bağlantıları bırakır (Windows'ta dosya kilidi kalmasın)."""
    if storage is None:
        return
    remove = getattr(storage, "remove_session", None)
    if callable(remove):
        remove()
    engine = getattr(storage, "engine", None)
    if engine is not None:
        engine.dispose()


# ---------------------------------------------------------------------------
# Study açma / oluşturma
# ---------------------------------------------------------------------------


def _identity(cfg: Config) -> dict[str, Any]:
    return {"model_key": cfg.model.key, "timm_id": cfg.model.timm_id,
            "common_config_hash": cfg.common_config_hash, "search_settings_hash": cfg.search_settings_hash}


def _versions() -> dict[str, Any]:
    env = environment_summary()
    return {"optuna": optuna.__version__, "timm": env["timm"], "torch": env["torch"], "python": env["python"]}


def check_study_identity(study: optuna.Study, cfg: Config) -> None:
    attrs = study.user_attrs
    mismatched = {k: {"study": attrs.get(k), "config": v} for k, v in _identity(cfg).items() if attrs.get(k) != v}
    if mismatched:
        raise SearchError(
            f"Study '{study.study_name}' farklı ayarlarla oluşturulmuş; denemeler karışmasın diye durduruldu: "
            f"{mismatched}. Eski study dosyasını bilinçli olarak başka yere taşıyın veya config'i geri alın."
        )


def open_or_create_study(cfg: Config, storage: optuna.storages.RDBStorage, name: str, log, *,
                         create: bool = True, record_session: bool = True) -> tuple[optuna.Study, dict[str, Any]]:
    """Study'yi açar; yoksa oluşturur, kimlik/sürüm bilgisini yazar ve başlangıç yapılandırmalarını kuyruğa alır.

    record_session=True -> bu oturumun TPE tohumu study.user_attrs["sampler_seeds"] listesine eklenir.
    """
    existing = name in optuna.study.get_all_study_names(storage)
    info: dict[str, Any] = {"study_name": name, "created": False}
    if existing:
        probe = optuna.load_study(study_name=name, storage=storage)
        if not probe.user_attrs.get("initialized"):
            trials = probe.get_trials(deepcopy=False)
            if any(t.state != TrialState.WAITING for t in trials):
                raise SearchError(f"Study '{name}' yarım oluşturulmuş ama içinde koşmuş deneme var; elle inceleyin.")
            log.warning("Study '%s' yarım oluşturulmuş (başlangıç kuyruğu tamamlanmamış); silinip yeniden kuruluyor.", name)
            optuna.delete_study(study_name=name, storage=storage)
            existing = False
        else:
            check_study_identity(probe, cfg)
            current = _versions()
            for k, v in (probe.user_attrs.get("versions") or {}).items():
                if current.get(k) != v:
                    log.warning("Sürüm farkı: study %s=%s, şimdi %s (yalnızca uyarı)", k, v, current.get(k))
    if not existing:
        if not create:
            raise SearchError(f"Study '{name}' bulunamadı ({storage.url}). Önce: python scripts/tune.py --step search")
        study = optuna.create_study(study_name=name, storage=storage, direction=cfg.optuna.direction,
                                    sampler=make_sampler(cfg, 0), pruner=make_pruner(cfg))
        for k, v in _identity(cfg).items():
            study.set_user_attr(k, v)
        study.set_user_attr("versions", _versions())
        study.set_user_attr("created_at", now_iso())
        study.set_user_attr("sampler_seeds", [])
        startup = startup_params(cfg)
        for params in startup:
            study.enqueue_trial(params, skip_if_exists=False)
        study.set_user_attr("startup_params", startup)
        study.set_user_attr("initialized", True)
        info["created"] = True
        log.info("Study oluşturuldu: %s | %d başlangıç yapılandırması kuyruğa alındı", name, len(startup))
        n_existing = 0  # süreç başladığında depolamada deneme yoktu (kuyruk bu oturumda eklendi)
    else:
        n_existing = len(optuna.load_study(study_name=name, storage=storage).get_trials(deepcopy=False))
    study = optuna.load_study(study_name=name, storage=storage, sampler=make_sampler(cfg, n_existing),
                              pruner=make_pruner(cfg))
    seed = cfg.optuna.sampler.seed + n_existing
    info.update(n_existing=n_existing, sampler_seed=seed)
    if record_session:
        seeds = list(study.user_attrs.get("sampler_seeds") or [])
        seeds.append({"seed": seed, "n_existing_trials": n_existing, "started_at": now_iso()})
        study.set_user_attr("sampler_seeds", seeds)
    return study, info


def count_finished(study: optuna.Study) -> int:
    return len(study.get_trials(deepcopy=False, states=FINISHED_STATES))


def fail_stale_trials_and_wait(study: optuna.Study, log, *, max_wait_s: float | None = None) -> list[int]:
    """Önceki oturumdan RUNNING kalan denemeleri FAIL yapar (RetryFailedTrialCallback aynı parametreleri kuyruğa alır).

    Kalp atışı GRACE_PERIOD_S dolmamış RUNNING deneme bayat sayılmaz; dolana kadar beklenir. Süre içinde
    bayatlamazsa aynı study'de çalışan başka bir süreç vardır -> SearchError (iki süreç aynı study'ye yazmasın).
    """
    limit = (GRACE_PERIOD_S + 2 * HEARTBEAT_INTERVAL_S) if max_wait_s is None else max_wait_s
    deadline = time.monotonic() + limit
    failed: list[int] = []
    announced = False
    while True:
        before = {t.number for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            optuna.storages.fail_stale_trials(study)
        after = {t.number for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))}
        failed.extend(sorted(before - after))
        if not after:
            if failed:
                log.info("Önceki oturumdan kalan RUNNING deneme(ler) FAIL yapıldı ve yeniden kuyruğa alındı: %s", failed)
            return failed
        if time.monotonic() > deadline:
            raise SearchError(
                f"RUNNING deneme(ler) {sorted(after)} {limit:.0f} s içinde bayatlamadı: aynı study'de çalışan başka bir "
                "süreç var gibi görünüyor. O süreci durdurun veya bitmesini bekleyin."
            )
        if not announced:
            log.info("Önceki oturumdan RUNNING deneme(ler) %s: kalp atışı %d s gelmeyince FAIL sayılacak; bekleniyor...",
                     sorted(after), GRACE_PERIOD_S)
            announced = True
        time.sleep(STALE_POLL_S)


def requeue_unretried_failures(study: optuna.Study, log) -> list[int]:
    """Yeniden kuyruğa alınmamış FAIL denemeleri (bellek yetmezliği, kesme vb.) aynı parametrelerle kuyruğa alır.

    Bayat denemeler için bunu depolamanın geri çağırması zaten yapar; burada aynı geri çağırma doğrudan kullanılır,
    böylece başlangıç yapılandırmaları kaybolmaz. Zincir başına en çok MAX_RETRY yeniden deneme.
    """
    trials = study.get_trials(deepcopy=False)
    retried = {t.system_attrs.get("failed_trial") for t in trials}
    cb = _retry_callback()
    requeued: list[int] = []
    for t in trials:
        if t.state != TrialState.FAIL or t.number in retried or not t.params:
            continue
        before = len(study.get_trials(deepcopy=False, states=(TrialState.WAITING,)))
        cb(study, t)
        if len(study.get_trials(deepcopy=False, states=(TrialState.WAITING,))) > before:
            requeued.append(t.number)
    if requeued:
        log.info("FAIL deneme(ler) aynı parametrelerle yeniden kuyruğa alındı: %s", requeued)
    return requeued


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


def trial_dir(trials_root: Path, number: int) -> Path:
    return trials_root / f"trial_{number:03d}"


def _clear_trial_dir(run_dir: Path) -> None:
    """Aynı numaralı eski deneme çıktıları (ör. yedekten geri yüklenen study) yenileriyle karışmasın."""
    if not run_dir.exists():
        return
    for name in TRIAL_FILES + ("run_failed.json",):
        p = run_dir / name
        if p.exists():
            p.unlink()


def make_objective(cfg: Config, *, label_map: dict[str, int], train_scan, val_scan, trials_root: Path,
                   device: torch.device, amp_dtype: torch.dtype | None, log,
                   run_epochs: int | None = None, max_train_batches: int | None = None,
                   max_val_batches: int | None = None,
                   epoch_hook: Callable[[optuna.Trial, int, dict[str, Any]], None] | None = None
                   ) -> Callable[[optuna.Trial], float]:
    """Optuna objective'i kurar.

    run_epochs None -> optuna.trial_epochs (smoke kısaltılmış değerini verir). Kosinüs çizelgesi koşulan epoch
    sayısına göre kurulur. epoch_hook yalnızca denetim içindir (smoke: parametreler modele ulaştı mı).
    """
    if len(cfg.data.arms) != 1:
        raise SearchError(f"Arama tek kolda yapılır; data.arms={list(cfg.data.arms)}")
    arm = cfg.data.arms[0]
    epochs = cfg.optuna.trial_epochs if run_epochs is None else int(run_epochs)
    seed = cfg.optuna.trial_seed

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, cfg)
        cfg_t = override_train(cfg, **params, epochs=cfg.optuna.trial_epochs)
        run_dir = trial_dir(trials_root, trial.number)
        _clear_trial_dir(run_dir)
        st: dict[str, Any] = {"best": -math.inf, "best_epoch": 0, "vf1": [], "vloss": [], "tloss": [], "peak": None}

        def on_epoch(epoch: int, m: dict[str, Any]) -> None:
            st["vf1"].append(float(m["val_macro_f1"]))
            st["vloss"].append(float(m["val_loss"]))
            st["tloss"].append(float(m["train_loss"]))
            if m["val_macro_f1"] > st["best"]:  # eşitlikte ilk ulaşılan epoch (best.pt kuralıyla aynı)
                st["best"], st["best_epoch"] = float(m["val_macro_f1"]), epoch
            if device.type == "cuda":
                st["peak"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
            trial.report(st["best"], step=epoch)
            if epoch_hook is not None:
                epoch_hook(trial, epoch, m)
            if trial.should_prune():
                raise optuna.TrialPruned(f"epoch {epoch}: budandı (o ana kadarki en iyi {st['best']:.4f})")

        t0 = time.perf_counter()
        status = "running"
        try:
            summary = run_training(cfg_t, arm, seed, label_map, train_scan, val_scan, run_dir, device, amp_dtype, log,
                                   epochs=epochs, max_train_batches=max_train_batches, max_val_batches=max_val_batches,
                                   step_name="trial", epoch_callback=on_epoch, save_checkpoints=False)
            status = "complete"
            if not math.isclose(float(summary["val_macro_f1"]), st["best"], abs_tol=1e-12):
                raise SearchError(f"deneme {trial.number}: run_summary en iyi değeri ile bildirilen değer farklı")
            return st["best"]
        except TrainingUnstable as e:
            status = "unstable"
            log.warning("[deneme %d] kararsız (sonlu olmayan kayıp): %s -> PRUNED olarak kapatılıyor; "
                        "hiçbir ayar değiştirilmedi.", trial.number, e)
            raise optuna.TrialPruned(f"kararsız: {e}") from e
        except optuna.TrialPruned:
            status = "pruned"
            raise
        except torch.cuda.OutOfMemoryError:
            status = "oom"
            raise
        except BaseException:
            status = "failed"
            raise
        finally:
            seconds = round(time.perf_counter() - t0, 1)
            attrs = {
                "status": status,
                "best_epoch": st["best_epoch"],
                "best_value": st["best"] if st["vf1"] else None,
                "epochs_run": len(st["vf1"]),
                "val_macro_f1_per_epoch": st["vf1"],
                "val_loss_per_epoch": st["vloss"],
                "train_loss_per_epoch": st["tloss"],
                "seconds": seconds,
                "cuda_max_memory_allocated_gb": st["peak"],
                "unstable": status == "unstable",
                "run_dir": str(run_dir),
            }
            try:
                for k, v in attrs.items():
                    trial.set_user_attr(k, v)
                if status in ("pruned", "unstable"):
                    write_json(run_dir / RUN_SUMMARY_FILENAME,
                               {"status": status, "step": "trial", "trial_number": trial.number, "params": params,
                                **attrs, "common_config_hash": cfg.common_config_hash,
                                "search_settings_hash": cfg.search_settings_hash, "finished_at": now_iso()})
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    return objective


# ---------------------------------------------------------------------------
# study.optimize geri çağırmaları
# ---------------------------------------------------------------------------


def last_reported(t: FrozenTrial) -> float | None:
    if not t.intermediate_values:
        return None
    return float(t.intermediate_values[max(t.intermediate_values)])


def trial_value(t: FrozenTrial) -> float | None:
    """COMPLETE -> değer; PRUNED -> son bildirilen değer; diğerleri None."""
    if t.state == TrialState.COMPLETE:
        return float(t.value) if t.value is not None else None
    if t.state == TrialState.PRUNED:
        return last_reported(t)
    return None


def format_params(params: dict[str, Any]) -> str:
    return " ".join(f"{k}={params[k]:.3g}" for k in SEARCH_PARAMS if k in params)


class TrialLogger:
    """Her deneme sonunda tek satır: no, durum, parametreler, değer, o ana kadarki en iyi, süre."""

    def __init__(self, log, budget: int) -> None:
        self.log = log
        self.budget = budget

    def __call__(self, study: optuna.Study, trial: FrozenTrial) -> None:
        complete = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        best = max(complete, key=lambda t: (t.value, -t.number)) if complete else None
        value = trial_value(trial)
        state = trial.state.name + (" (kararsız)" if trial.user_attrs.get("unstable") else "")
        secs = trial.user_attrs.get("seconds")
        if secs is None and trial.duration is not None:
            secs = trial.duration.total_seconds()
        self.log.info("[deneme %3d] %-20s | %s | değer %s | en iyi %s | %s | sayılan %d/%d",
                      trial.number, state, format_params(trial.params),
                      f"{value:.4f}" if value is not None else "-",
                      f"{best.value:.4f} (#{best.number})" if best else "-",
                      f"{secs:.0f}s" if secs is not None else "-", count_finished(study), self.budget)


class BackupCallback:
    def __init__(self, paths: StoragePaths, log) -> None:
        self.paths = paths
        self.log = log

    def __call__(self, study: optuna.Study, trial: FrozenTrial) -> None:  # noqa: ARG002
        backup_now(self.paths, self.log)


def max_trials_callback(n_trials: int) -> optuna.study.MaxTrialsCallback:
    return optuna.study.MaxTrialsCallback(n_trials, states=FINISHED_STATES)
