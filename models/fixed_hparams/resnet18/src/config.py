"""Tek config.yaml dosyasının yüklenmesi, doğrulanması ve çözümlenmesi.

Kullanım:
    from src.config import load_config
    cfg = load_config()                       # <proje kökü>/config.yaml
    cfg.data.split_dir("original", "train")   # çözümlenmiş mutlak yol
    cfg.run_dir("original", seed=0)           # outputs/fold0/original/seed0
    cfg.common_config_hash                    # input+augment+train bloklarının SHA-256'sı

Kurallar:
  * Bütün ayarlar config.yaml'dadır; kodda sabit değer yoktur.
  * Eksik anahtar, tanınmayan anahtar, yanlış tür veya "<...>" biçiminde bırakılmış yer
    tutucu yol -> tek seferde, anlaşılır bir ConfigError.
  * Sessiz geri düşüş yoktur.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"

# Ortak-blok özetine giren bloklar (dört model klasöründe aynı olmalı).
COMMON_HASH_BLOCKS: tuple[str, ...] = ("input", "augment", "train")

# Kodun tanıdığı seçenek kümeleri (ayar değerleri değil, uygulanmış seçenekler).
TOP_LEVEL_BLOCKS = ("model", "data", "input", "augment", "train", "smoke", "runtime", "output")
ARMS = ("original", "processed")
SPLITS = ("train", "val", "test")
LAYOUTS = ("class_folders",)
RESIZE_MODES = ("squash", "center_crop", "pad")
OPTIMIZERS = ("adamw", "adam", "sgd")
SCHEDULERS = ("cosine", "none")
AMP_DTYPES = ("bf16", "fp16", "none")
FINETUNE_MODES = ("full", "head")
EARLY_STOPPING_METRICS = ("val_macro_f1", "val_loss", "val_acc")
COLOR_JITTER_KEYS = ("brightness", "contrast", "saturation", "hue")

_PLACEHOLDER_RE = re.compile(r"^\s*<[^<>]*>\s*$")
_DEVICE_RE = re.compile(r"^(cpu|cuda(:\d+)?)$")


class ConfigError(ValueError):
    """Eksik veya hatalı yapılandırma (bütün sorunlar tek mesajda listelenir)."""


# ---------------------------------------------------------------------------
# Yapılandırma veri sınıfları
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelCfg:
    key: str
    timm_id: str
    pretrained: bool
    create_kwargs: dict[str, Any]


@dataclass(frozen=True)
class SplitPaths:
    train: Path
    val: Path
    test: Path

    def for_split(self, split: str) -> Path:
        if split not in SPLITS:
            raise KeyError(f"Bilinmeyen bölüm: {split!r} (beklenen: {', '.join(SPLITS)})")
        return getattr(self, split)


@dataclass(frozen=True)
class LeakCheckCfg:
    enabled: bool
    phash_max_distance: int


@dataclass(frozen=True)
class DataCfg:
    arms: tuple[str, ...]
    paths: dict[str, SplitPaths]  # kol -> bölüm yolları (yalnızca arms içindeki kollar çözümlenir)
    fold_id: int
    layout: str
    num_workers: int
    leak_check: LeakCheckCfg

    def split_dir(self, arm: str, split: str) -> Path:
        if arm not in self.paths:
            raise KeyError(f"Kol {arm!r} data.arms içinde değil (arms={list(self.arms)})")
        return self.paths[arm].for_split(split)


@dataclass(frozen=True)
class InputCfg:
    size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    resize_mode: str


@dataclass(frozen=True)
class ColorJitterCfg:
    brightness: float
    contrast: float
    saturation: float
    hue: float


@dataclass(frozen=True)
class AugmentCfg:
    hflip: bool
    vflip: bool
    rotation_deg: float
    color: ColorJitterCfg | None  # None = kapalı
    mixup: float
    cutmix: float


@dataclass(frozen=True)
class EarlyStoppingCfg:
    metric: str
    patience: int  # 0 = kapalı


@dataclass(frozen=True)
class TrainCfg:
    batch_size: int
    epochs: int
    optimizer: str
    lr: float
    weight_decay: float
    wd_exclude_bias_norm: bool
    scheduler: str
    warmup_epochs: int
    label_smoothing: float
    drop_path_rate: float
    grad_clip_norm: float | None  # None = kapalı
    amp_dtype: str
    finetune: str
    early_stopping: EarlyStoppingCfg
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class SmokeCfg:
    epochs: int
    max_train_batches: int
    max_val_batches: int


@dataclass(frozen=True)
class RuntimeCfg:
    device: str
    deterministic: bool


@dataclass(frozen=True)
class OutputCfg:
    output_root: Path
    results_root: Path
    save_best: bool
    save_last: bool


@dataclass(frozen=True)
class Config:
    model: ModelCfg
    data: DataCfg
    input: InputCfg
    augment: AugmentCfg
    train: TrainCfg
    smoke: SmokeCfg
    runtime: RuntimeCfg
    output: OutputCfg
    common_config_hash: str
    config_path: Path
    project_root: Path
    raw: dict[str, Any]

    @property
    def common_config_hash_short(self) -> str:
        return self.common_config_hash[:12]

    def run_dir(self, arm: str, seed: int) -> Path:
        """Çalışma klasörü düzeni: outputs/fold<fold_id>/<kol>/seed<tohum>/"""
        if arm not in self.data.arms:
            raise KeyError(f"Kol {arm!r} data.arms içinde değil (arms={list(self.data.arms)})")
        return self.output.output_root / f"fold{self.data.fold_id}" / arm / f"seed{seed}"

    def to_resolved_dict(self) -> dict[str, Any]:
        """Çözümlenmiş (mutlak yollu) ayarların düz sözlük biçimi."""
        return {
            "model": {
                "key": self.model.key,
                "timm_id": self.model.timm_id,
                "pretrained": self.model.pretrained,
                "create_kwargs": dict(self.model.create_kwargs),
            },
            "data": {
                "arms": list(self.data.arms),
                "paths": {
                    arm: {split: str(sp.for_split(split)) for split in SPLITS}
                    for arm, sp in self.data.paths.items()
                },
                "fold_id": self.data.fold_id,
                "layout": self.data.layout,
                "num_workers": self.data.num_workers,
                "leak_check": {
                    "enabled": self.data.leak_check.enabled,
                    "phash_max_distance": self.data.leak_check.phash_max_distance,
                },
            },
            "input": {
                "size": self.input.size,
                "mean": list(self.input.mean),
                "std": list(self.input.std),
                "resize_mode": self.input.resize_mode,
            },
            "augment": {
                "hflip": self.augment.hflip,
                "vflip": self.augment.vflip,
                "rotation_deg": self.augment.rotation_deg,
                "color": (
                    None
                    if self.augment.color is None
                    else {k: getattr(self.augment.color, k) for k in COLOR_JITTER_KEYS}
                ),
                "mixup": self.augment.mixup,
                "cutmix": self.augment.cutmix,
            },
            "train": {
                "batch_size": self.train.batch_size,
                "epochs": self.train.epochs,
                "optimizer": self.train.optimizer,
                "lr": self.train.lr,
                "weight_decay": self.train.weight_decay,
                "wd_exclude_bias_norm": self.train.wd_exclude_bias_norm,
                "scheduler": self.train.scheduler,
                "warmup_epochs": self.train.warmup_epochs,
                "label_smoothing": self.train.label_smoothing,
                "drop_path_rate": self.train.drop_path_rate,
                "grad_clip_norm": self.train.grad_clip_norm,
                "amp_dtype": self.train.amp_dtype,
                "finetune": self.train.finetune,
                "early_stopping": {
                    "metric": self.train.early_stopping.metric,
                    "patience": self.train.early_stopping.patience,
                },
                "seeds": list(self.train.seeds),
            },
            "smoke": {
                "epochs": self.smoke.epochs,
                "max_train_batches": self.smoke.max_train_batches,
                "max_val_batches": self.smoke.max_val_batches,
            },
            "runtime": {"device": self.runtime.device, "deterministic": self.runtime.deterministic},
            "output": {
                "output_root": str(self.output.output_root),
                "results_root": str(self.output.results_root),
                "save_best": self.output.save_best,
                "save_last": self.output.save_last,
            },
            "common_config_hash": self.common_config_hash,
            "common_config_hash_blocks": list(COMMON_HASH_BLOCKS),
        }


# ---------------------------------------------------------------------------
# Doğrulayıcı
# ---------------------------------------------------------------------------


class _Validator:
    """Hataları biriktirir; sonunda hepsi tek ConfigError olarak fırlatılır."""

    def __init__(self, base_dir: Path) -> None:
        self.errors: list[str] = []
        self.base_dir = base_dir

    def error(self, key: str, msg: str) -> None:
        self.errors.append(f"  - {key}: {msg}")

    # --- yapı -------------------------------------------------------------
    def mapping(self, raw: Any, key: str, allowed: Iterable[str], required: Iterable[str]) -> dict:
        if not isinstance(raw, Mapping):
            self.error(key, f"bir eşleme (anahtar: değer bloğu) olmalı, {type(raw).__name__} bulundu")
            return {}
        allowed_set, required_set = set(allowed), set(required)
        for k in raw:
            if k not in allowed_set:
                self.error(f"{key}.{k}", "tanınmayan anahtar (yazım hatası?)")
        for k in sorted(required_set):
            if k not in raw:
                self.error(f"{key}.{k}", "eksik zorunlu anahtar")
        return dict(raw)

    # --- skaler türler ---------------------------------------------------------
    def get_bool(self, d: Mapping, key: str, full: str) -> bool | None:
        if key not in d:
            return None
        v = d[key]
        if isinstance(v, bool):
            return v
        self.error(full, f"true/false olmalı, {v!r} bulundu")
        return None

    def get_int(self, d: Mapping, key: str, full: str, *, min_value: int | None = None) -> int | None:
        if key not in d:
            return None
        v = d[key]
        if isinstance(v, bool) or not isinstance(v, int):
            self.error(full, f"tam sayı olmalı, {v!r} bulundu")
            return None
        if min_value is not None and v < min_value:
            self.error(full, f">= {min_value} olmalı, {v} bulundu")
            return None
        return v

    def get_float(
        self,
        d: Mapping,
        key: str,
        full: str,
        *,
        min_value: float | None = None,
        max_value: float | None = None,
        exclusive_min: bool = False,
        exclusive_max: bool = False,
    ) -> float | None:
        if key not in d:
            return None
        v = d[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            hint = ""
            if isinstance(v, str):
                hint = " (YAML'da 1e-4 metin sayılır; 1.0e-4 yazın)"
            self.error(full, f"sayı olmalı, {v!r} bulundu{hint}")
            return None
        v = float(v)
        if min_value is not None and (v <= min_value if exclusive_min else v < min_value):
            op = ">" if exclusive_min else ">="
            self.error(full, f"{op} {min_value} olmalı, {v} bulundu")
            return None
        if max_value is not None and (v >= max_value if exclusive_max else v > max_value):
            op = "<" if exclusive_max else "<="
            self.error(full, f"{op} {max_value} olmalı, {v} bulundu")
            return None
        return v

    def get_str(self, d: Mapping, key: str, full: str, *, choices: Iterable[str] | None = None) -> str | None:
        if key not in d:
            return None
        v = d[key]
        if not isinstance(v, str) or not v.strip():
            self.error(full, f"boş olmayan metin olmalı, {v!r} bulundu")
            return None
        if _PLACEHOLDER_RE.match(v):
            self.error(full, f"yer tutucu doldurulmamış: {v!r}")
            return None
        if choices is not None and v not in tuple(choices):
            self.error(full, f"{v!r} desteklenmiyor; seçenekler: {', '.join(choices)}")
            return None
        return v

    def get_float_list(self, d: Mapping, key: str, full: str, length: int, *, positive: bool = False):
        if key not in d:
            return None
        v = d[key]
        if not isinstance(v, (list, tuple)) or len(v) != length:
            self.error(full, f"{length} elemanlı liste olmalı, {v!r} bulundu")
            return None
        out = []
        for i, x in enumerate(v):
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                self.error(f"{full}[{i}]", f"sayı olmalı, {x!r} bulundu")
                return None
            if positive and x <= 0:
                self.error(f"{full}[{i}]", f"> 0 olmalı, {x} bulundu")
                return None
            out.append(float(x))
        return tuple(out)

    # --- yollar ------------------------------------------------------------
    def get_dir(self, d: Mapping, key: str, full: str, *, must_exist: bool) -> Path | None:
        s = self.get_str(d, key, full)
        if s is None:
            return None
        expanded = os.path.expandvars(os.path.expanduser(s))
        p = Path(expanded)
        if not p.is_absolute():
            p = self.base_dir / p
        p = p.resolve()
        if must_exist and not p.is_dir():
            self.error(full, f"klasör bulunamadı: {p}")
            return None
        return p

    def finish(self, config_path: Path) -> None:
        if self.errors:
            raise ConfigError(
                f"{config_path} dosyasında {len(self.errors)} sorun var:\n" + "\n".join(self.errors)
            )


# ---------------------------------------------------------------------------
# Yükleme
# ---------------------------------------------------------------------------


def compute_common_config_hash(raw: Mapping[str, Any]) -> str:
    """input, augment ve train bloklarının (anahtarlar sıralı) SHA-256 özeti.

    YAML'dan okunan ham değerler kanonik JSON'a (sort_keys, boşluksuz) çevrilir ve
    özetlenir. Dört model klasöründe bloklar birebir aynıysa özet aynıdır.
    """
    payload = {k: raw.get(k) for k in COMMON_HASH_BLOCKS}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: str | Path | None = None) -> Config:
    """config.yaml'ı yükler, doğrular ve çözümler. Hatalar tek ConfigError'da toplanır."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise ConfigError(f"config.yaml bulunamadı: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        try:
            raw = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigError(f"{config_path} YAML olarak okunamadı: {e}") from e
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{config_path} en üst düzeyde bir eşleme olmalı")

    base_dir = config_path.parent
    v = _Validator(base_dir)
    v.mapping(raw, "config", TOP_LEVEL_BLOCKS, TOP_LEVEL_BLOCKS)

    # ---- model ----------------------------------------------------------------
    m = v.mapping(raw.get("model", {}), "model", ("key", "timm_id", "pretrained", "create_kwargs"),
                  ("key", "timm_id", "pretrained", "create_kwargs"))
    model_key = v.get_str(m, "key", "model.key")
    timm_id = v.get_str(m, "timm_id", "model.timm_id")
    pretrained = v.get_bool(m, "pretrained", "model.pretrained")
    create_kwargs = m.get("create_kwargs")
    if create_kwargs is None:
        create_kwargs = {}
    if not isinstance(create_kwargs, Mapping):
        v.error("model.create_kwargs", f"eşleme olmalı ({{}} boş bırakılabilir), {create_kwargs!r} bulundu")
        create_kwargs = {}

    # ---- data -------------------------------------------------------------------
    d = v.mapping(
        raw.get("data", {}), "data",
        ("train_path", "val_path", "test_path", "processed", "arms", "fold_id", "layout", "num_workers", "leak_check"),
        ("train_path", "val_path", "test_path", "processed", "arms", "fold_id", "layout", "num_workers", "leak_check"),
    )
    arms_raw = d.get("arms")
    arms: tuple[str, ...] = ()
    if not isinstance(arms_raw, list) or not arms_raw:
        v.error("data.arms", f"boş olmayan liste olmalı, {arms_raw!r} bulundu")
    else:
        bad = [a for a in arms_raw if a not in ARMS]
        if bad:
            v.error("data.arms", f"bilinmeyen kol(lar): {bad}; seçenekler: {', '.join(ARMS)}")
        elif len(set(arms_raw)) != len(arms_raw):
            v.error("data.arms", "kollar tekrar etmemeli")
        else:
            arms = tuple(arms_raw)

    paths: dict[str, SplitPaths] = {}
    if "original" in arms:
        tr = v.get_dir(d, "train_path", "data.train_path", must_exist=True)
        va = v.get_dir(d, "val_path", "data.val_path", must_exist=True)
        te = v.get_dir(d, "test_path", "data.test_path", must_exist=True)
        if None not in (tr, va, te):
            paths["original"] = SplitPaths(tr, va, te)  # type: ignore[arg-type]
    pr = v.mapping(d.get("processed", {}), "data.processed",
                   ("train_path", "val_path", "test_path"), ("train_path", "val_path", "test_path"))
    if "processed" in arms:
        tr = v.get_dir(pr, "train_path", "data.processed.train_path", must_exist=True)
        va = v.get_dir(pr, "val_path", "data.processed.val_path", must_exist=True)
        te = v.get_dir(pr, "test_path", "data.processed.test_path", must_exist=True)
        if None not in (tr, va, te):
            paths["processed"] = SplitPaths(tr, va, te)  # type: ignore[arg-type]
    if len(paths) == 2:
        for split in SPLITS:
            if paths["original"].for_split(split) == paths["processed"].for_split(split):
                v.error(f"data.processed.{split}_path", "original kol ile aynı klasörü gösteriyor")
    for arm, sp in paths.items():
        seen: dict[Path, str] = {}
        for split in SPLITS:
            p = sp.for_split(split)
            if p in seen:
                v.error(f"data.{'' if arm == 'original' else 'processed.'}{split}_path",
                        f"{seen[p]} bölümüyle aynı klasör: {p}")
            seen[p] = split

    fold_id = v.get_int(d, "fold_id", "data.fold_id", min_value=0)
    layout = v.get_str(d, "layout", "data.layout", choices=LAYOUTS)
    num_workers = v.get_int(d, "num_workers", "data.num_workers", min_value=0)
    lc = v.mapping(d.get("leak_check", {}), "data.leak_check",
                   ("enabled", "phash_max_distance"), ("enabled", "phash_max_distance"))
    lc_enabled = v.get_bool(lc, "enabled", "data.leak_check.enabled")
    lc_dist = v.get_int(lc, "phash_max_distance", "data.leak_check.phash_max_distance", min_value=0)

    # ---- input --------------------------------------------------------------------
    inp = v.mapping(raw.get("input", {}), "input", ("size", "mean", "std", "resize_mode"),
                    ("size", "mean", "std", "resize_mode"))
    size = v.get_int(inp, "size", "input.size", min_value=1)
    mean = v.get_float_list(inp, "mean", "input.mean", 3)
    std = v.get_float_list(inp, "std", "input.std", 3, positive=True)
    resize_mode = v.get_str(inp, "resize_mode", "input.resize_mode", choices=RESIZE_MODES)

    # ---- augment --------------------------------------------------------------------
    ag = v.mapping(raw.get("augment", {}), "augment",
                   ("hflip", "vflip", "rotation_deg", "color", "mixup", "cutmix"),
                   ("hflip", "vflip", "rotation_deg", "color", "mixup", "cutmix"))
    hflip = v.get_bool(ag, "hflip", "augment.hflip")
    vflip = v.get_bool(ag, "vflip", "augment.vflip")
    rotation_deg = v.get_float(ag, "rotation_deg", "augment.rotation_deg", min_value=0.0, max_value=180.0)
    color_raw = ag.get("color", None)
    color: ColorJitterCfg | None = None
    if color_raw is False or color_raw is None:
        color = None
    elif color_raw is True:
        v.error("augment.color", "true yerine büyüklükleri yazın: "
                "{brightness: 0.1, contrast: 0.1, saturation: 0.1, hue: 0.0} (kapalı için false)")
    elif isinstance(color_raw, Mapping):
        cj = v.mapping(color_raw, "augment.color", COLOR_JITTER_KEYS, COLOR_JITTER_KEYS)
        vals = {
            k: v.get_float(cj, k, f"augment.color.{k}", min_value=0.0,
                           max_value=(0.5 if k == "hue" else None))
            for k in COLOR_JITTER_KEYS
        }
        if None not in vals.values():
            color = ColorJitterCfg(**vals)  # type: ignore[arg-type]
    else:
        v.error("augment.color", f"false veya eşleme olmalı, {color_raw!r} bulundu")
    mixup = v.get_float(ag, "mixup", "augment.mixup", min_value=0.0)
    cutmix = v.get_float(ag, "cutmix", "augment.cutmix", min_value=0.0)

    # ---- train ----------------------------------------------------------------------
    train_keys = ("batch_size", "epochs", "optimizer", "lr", "weight_decay", "wd_exclude_bias_norm",
                  "scheduler", "warmup_epochs", "label_smoothing", "drop_path_rate", "grad_clip_norm",
                  "amp_dtype", "finetune", "early_stopping", "seeds")
    t = v.mapping(raw.get("train", {}), "train", train_keys, train_keys)
    batch_size = v.get_int(t, "batch_size", "train.batch_size", min_value=1)
    epochs = v.get_int(t, "epochs", "train.epochs", min_value=1)
    optimizer = v.get_str(t, "optimizer", "train.optimizer", choices=OPTIMIZERS)
    lr = v.get_float(t, "lr", "train.lr", min_value=0.0, exclusive_min=True)
    weight_decay = v.get_float(t, "weight_decay", "train.weight_decay", min_value=0.0)
    wd_excl = v.get_bool(t, "wd_exclude_bias_norm", "train.wd_exclude_bias_norm")
    scheduler = v.get_str(t, "scheduler", "train.scheduler", choices=SCHEDULERS)
    warmup_epochs = v.get_int(t, "warmup_epochs", "train.warmup_epochs", min_value=0)
    if warmup_epochs is not None and epochs is not None and warmup_epochs >= epochs:
        v.error("train.warmup_epochs", f"epochs ({epochs}) değerinden küçük olmalı, {warmup_epochs} bulundu")
    label_smoothing = v.get_float(t, "label_smoothing", "train.label_smoothing", min_value=0.0,
                                  max_value=1.0, exclusive_max=True)
    drop_path_rate = v.get_float(t, "drop_path_rate", "train.drop_path_rate", min_value=0.0,
                                 max_value=1.0, exclusive_max=True)
    grad_clip_norm: float | None
    gc_raw = t.get("grad_clip_norm", None)
    if gc_raw is None or gc_raw == 0:
        grad_clip_norm = None
    else:
        grad_clip_norm = v.get_float(t, "grad_clip_norm", "train.grad_clip_norm", min_value=0.0, exclusive_min=True)
    amp_dtype = v.get_str(t, "amp_dtype", "train.amp_dtype", choices=AMP_DTYPES)
    finetune = v.get_str(t, "finetune", "train.finetune", choices=FINETUNE_MODES)
    es = v.mapping(t.get("early_stopping", {}), "train.early_stopping", ("metric", "patience"), ("metric", "patience"))
    es_metric = v.get_str(es, "metric", "train.early_stopping.metric", choices=EARLY_STOPPING_METRICS)
    es_patience = v.get_int(es, "patience", "train.early_stopping.patience", min_value=0)
    seeds_raw = t.get("seeds")
    seeds: tuple[int, ...] = ()
    if not isinstance(seeds_raw, list) or not seeds_raw:
        v.error("train.seeds", f"boş olmayan tam sayı listesi olmalı, {seeds_raw!r} bulundu")
    elif any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds_raw):
        v.error("train.seeds", f"bütün tohumlar >= 0 tam sayı olmalı, {seeds_raw!r} bulundu")
    elif len(set(seeds_raw)) != len(seeds_raw):
        v.error("train.seeds", "tohumlar tekrar etmemeli")
    else:
        seeds = tuple(seeds_raw)

    # ---- smoke / runtime / output -------------------------------------------------
    sm = v.mapping(raw.get("smoke", {}), "smoke", ("epochs", "max_train_batches", "max_val_batches"),
                   ("epochs", "max_train_batches", "max_val_batches"))
    sm_epochs = v.get_int(sm, "epochs", "smoke.epochs", min_value=1)
    sm_tb = v.get_int(sm, "max_train_batches", "smoke.max_train_batches", min_value=1)
    sm_vb = v.get_int(sm, "max_val_batches", "smoke.max_val_batches", min_value=1)

    rt = v.mapping(raw.get("runtime", {}), "runtime", ("device", "deterministic"), ("device", "deterministic"))
    device = v.get_str(rt, "device", "runtime.device")
    if device is not None and not _DEVICE_RE.match(device):
        v.error("runtime.device", f"cpu, cuda veya cuda:N olmalı, {device!r} bulundu")
    deterministic = v.get_bool(rt, "deterministic", "runtime.deterministic")

    out = v.mapping(raw.get("output", {}), "output", ("output_root", "results_root", "save_best", "save_last"),
                    ("output_root", "results_root", "save_best", "save_last"))
    output_root = v.get_dir(out, "output_root", "output.output_root", must_exist=False)
    results_root = v.get_dir(out, "results_root", "output.results_root", must_exist=False)
    save_best = v.get_bool(out, "save_best", "output.save_best")
    save_last = v.get_bool(out, "save_last", "output.save_last")

    v.finish(config_path)

    # Buraya gelindiyse hiçbir değer None değildir.
    cfg = Config(
        model=ModelCfg(key=model_key, timm_id=timm_id, pretrained=pretrained, create_kwargs=dict(create_kwargs)),  # type: ignore[arg-type]
        data=DataCfg(arms=arms, paths=paths, fold_id=fold_id, layout=layout, num_workers=num_workers,  # type: ignore[arg-type]
                     leak_check=LeakCheckCfg(enabled=lc_enabled, phash_max_distance=lc_dist)),  # type: ignore[arg-type]
        input=InputCfg(size=size, mean=mean, std=std, resize_mode=resize_mode),  # type: ignore[arg-type]
        augment=AugmentCfg(hflip=hflip, vflip=vflip, rotation_deg=rotation_deg, color=color,  # type: ignore[arg-type]
                           mixup=mixup, cutmix=cutmix),  # type: ignore[arg-type]
        train=TrainCfg(batch_size=batch_size, epochs=epochs, optimizer=optimizer, lr=lr,  # type: ignore[arg-type]
                       weight_decay=weight_decay, wd_exclude_bias_norm=wd_excl, scheduler=scheduler,  # type: ignore[arg-type]
                       warmup_epochs=warmup_epochs, label_smoothing=label_smoothing,  # type: ignore[arg-type]
                       drop_path_rate=drop_path_rate, grad_clip_norm=grad_clip_norm, amp_dtype=amp_dtype,  # type: ignore[arg-type]
                       finetune=finetune, early_stopping=EarlyStoppingCfg(metric=es_metric, patience=es_patience),  # type: ignore[arg-type]
                       seeds=seeds),
        smoke=SmokeCfg(epochs=sm_epochs, max_train_batches=sm_tb, max_val_batches=sm_vb),  # type: ignore[arg-type]
        runtime=RuntimeCfg(device=device, deterministic=deterministic),  # type: ignore[arg-type]
        output=OutputCfg(output_root=output_root, results_root=results_root, save_best=save_best, save_last=save_last),  # type: ignore[arg-type]
        common_config_hash=compute_common_config_hash(raw),
        config_path=config_path,
        project_root=base_dir,
        raw=dict(raw),
    )
    return cfg


# ---------------------------------------------------------------------------
# resolved_config.yaml
# ---------------------------------------------------------------------------


def write_resolved_config(cfg: Config, run_dir: Path, extra_meta: Mapping[str, Any] | None = None) -> Path:
    """Çözümlenmiş ayarları ve ortak-blok özetini run_dir/resolved_config.yaml olarak yazar."""
    from .utils import environment_summary, now_iso, to_jsonable  # döngüsel içe aktarmayı önler

    run_dir.mkdir(parents=True, exist_ok=True)
    env = environment_summary()
    doc: dict[str, Any] = cfg.to_resolved_dict()
    doc["meta"] = {
        "written_at": now_iso(),
        "config_path": str(cfg.config_path),
        "project_root": str(cfg.project_root),
        "python": env["python"],
        "torch": env["torch"],
        "torchvision": env["torchvision"],
        "timm": env["timm"],
        "cuda_runtime": env["cuda_runtime"],
        "gpu_names": env["gpu_names"],
    }
    if extra_meta:
        doc["meta"].update(dict(extra_meta))
    path = run_dir / "resolved_config.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(to_jsonable(doc), f, sort_keys=False, allow_unicode=True, default_flow_style=False)
    return path
