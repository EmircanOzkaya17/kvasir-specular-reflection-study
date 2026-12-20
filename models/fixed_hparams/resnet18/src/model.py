"""Model fabrikası: timm.create_model ile resnet18.a1_in1k, sınıf sayısına uyarlanmış başlık.

Kural 4: model kimliği aynen korunur. Kimlik timm'de yoksa veya ağırlık yüklenemezse
ModelError fırlatılır; başka modele ya da rastgele başlatmaya kod kendiliğinden geçmez.
"""

from __future__ import annotations

import math
from typing import Any

import timm
import torch
from timm.layers import DropPath
from torch import nn

from .config import Config

# pretrained_cfg karşılaştırmasında raporlanan anahtarlar
_PRETRAINED_CFG_KEYS = (
    "architecture", "tag", "hf_hub_id", "url", "num_classes", "input_size", "test_input_size",
    "crop_pct", "test_crop_pct", "crop_mode", "interpolation", "mean", "std", "pool_size",
    "first_conv", "classifier", "origin_url", "paper_ids", "license",
)


class ModelError(RuntimeError):
    """Model kimliği bulunamadı, ağırlık yüklenemedi veya başlık uyarlanamadı."""


def pretrained_id_available(timm_id: str) -> bool:
    return timm_id in timm.list_models(pretrained=True)


def similar_pretrained_ids(timm_id: str, limit: int = 10) -> list[str]:
    stem = timm_id.split(".")[0]
    return list(timm.list_pretrained(f"{stem}*"))[:limit]


def build_model(cfg: Config, num_classes: int, pretrained: bool | None = None) -> nn.Module:
    """Modeli kurar, ağırlıkları yükler, başlığı num_classes'a uyarlar, finetune kipini uygular.

    pretrained=None -> config.yaml (model.pretrained). False yalnızca kendi checkpoint'imizi geri
    yüklemek için boş iskelet kurarken kullanılır (aynı mimari, kimlik denetimi yine yapılır).
    """
    m = cfg.model
    if pretrained is None:
        pretrained = m.pretrained
    if not pretrained_id_available(m.timm_id):
        raise ModelError(
            f"model.timm_id={m.timm_id!r} timm {timm.__version__} içinde timm.list_models(pretrained=True) "
            f"listesinde yok. Benzer kimlikler: {similar_pretrained_ids(m.timm_id)}. "
            "Gereken adım: timm sürümünü veya kimliği doğrulayın. Başka modele geçiş yalnızca açık onayla."
        )
    try:
        model = timm.create_model(
            m.timm_id,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_path_rate=cfg.train.drop_path_rate,
            **m.create_kwargs,
        )
    except Exception as e:  # noqa: BLE001 - ne olduğunu olduğu gibi bildiriyoruz
        raise ModelError(
            f"timm.create_model({m.timm_id!r}, pretrained={pretrained}) başarısız: "
            f"{type(e).__name__}: {e}\n"
            "Ağırlık indirme hatasıysa internet/HF Hub erişimini (proxy, HF_HOME) kontrol edin. "
            "Rastgele başlatmaya (pretrained: false) geçiş yalnızca açık onayla yapılır."
        ) from e

    clf = model.get_classifier()
    out_features = getattr(clf, "out_features", None)
    if out_features != num_classes:
        raise ModelError(
            f"Sınıflandırıcı çıkışı {out_features}, beklenen {num_classes} (katman: {classifier_name(model)})"
        )
    apply_finetune_mode(model, cfg.train.finetune)
    return model


def apply_finetune_mode(model: nn.Module, mode: str) -> None:
    """full: bütün parametreler eğitilebilir. head: yalnızca sınıflandırıcı."""
    if mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        return
    if mode == "head":
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.get_classifier().parameters():
            p.requires_grad_(True)
        return
    raise ModelError(f"Desteklenmeyen train.finetune: {mode!r}")


def classifier_name(model: nn.Module) -> str:
    pc = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", {}) or {}
    name = pc.get("classifier")
    if name:
        return str(name)
    # Yedek: get_classifier() nesnesinin model içindeki adı
    clf = model.get_classifier()
    for n, mod in model.named_modules():
        if mod is clf:
            return n
    raise ModelError("Sınıflandırıcı katman adı belirlenemedi")


def pretrained_cfg_summary(model: nn.Module) -> dict[str, Any]:
    pc = dict(getattr(model, "pretrained_cfg", {}) or {})
    return {k: pc.get(k) for k in _PRETRAINED_CFG_KEYS if k in pc}


def _close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    try:
        return all(math.isclose(float(x), float(y), abs_tol=tol) for x, y in zip(a, b)) and len(a) == len(b)
    except (TypeError, ValueError):
        return False


def pretrained_cfg_diff(model: nn.Module, cfg: Config, our_interpolation: str) -> dict[str, Any]:
    """Ağırlık kartı (pretrained_cfg) ile config arasındaki farklar; yalnızca rapor."""
    pc = dict(getattr(model, "pretrained_cfg", {}) or {})
    size = cfg.input.size
    differences: dict[str, Any] = {}
    notes: list[str] = []

    in_size = tuple(pc.get("input_size", ()) or ())
    if in_size and tuple(in_size[1:]) != (size, size):
        differences["input_size"] = {"pretrained_cfg": list(in_size), "config": [3, size, size]}

    test_size = pc.get("test_input_size")
    if test_size and tuple(test_size[1:]) != (size, size):
        differences["test_input_size"] = {"pretrained_cfg": list(test_size), "config": [3, size, size]}
        notes.append(
            f"Ağırlık kartı test çözünürlüğü olarak {tuple(test_size[1:])} öneriyor; "
            f"girdi {size} px kalır (proje kararı)."
        )

    if "mean" in pc and not _close(pc["mean"], cfg.input.mean):
        differences["mean"] = {"pretrained_cfg": list(pc["mean"]), "config": list(cfg.input.mean)}
    if "std" in pc and not _close(pc["std"], cfg.input.std):
        differences["std"] = {"pretrained_cfg": list(pc["std"]), "config": list(cfg.input.std)}

    if pc.get("interpolation") and pc["interpolation"] != our_interpolation:
        differences["interpolation"] = {"pretrained_cfg": pc["interpolation"], "config": our_interpolation}

    # Bizim ön işlemede kırpma yok (squash/pad) veya crop_pct = 1.0 (center_crop).
    our_crop_pct = 1.0
    if pc.get("crop_pct") is not None and not math.isclose(float(pc["crop_pct"]), our_crop_pct, abs_tol=1e-6):
        differences["crop_pct"] = {"pretrained_cfg": pc["crop_pct"], "config": our_crop_pct,
                                   "config_resize_mode": cfg.input.resize_mode}
    if pc.get("test_crop_pct") is not None and not math.isclose(float(pc["test_crop_pct"]), our_crop_pct, abs_tol=1e-6):
        differences["test_crop_pct"] = {"pretrained_cfg": pc["test_crop_pct"], "config": our_crop_pct}

    if pc.get("num_classes") is not None:
        notes.append(f"Ağırlık kartı num_classes={pc['num_classes']}; görev başlığı yeni sınıf sayısıyla yeniden kuruldu.")

    return {"differences": differences, "notes": notes, "pretrained_cfg": pretrained_cfg_summary(model)}


def check_drop_path_accepted(cfg: Config, num_classes: int, probe_rate: float = 0.1) -> dict[str, Any]:
    """drop_path_rate'in model tarafından kabul edildiğini doğrular.

    pretrained=False ile ucuz bir deneme modeli kurulur (CPU) ve drop_prob > 0 olan DropPath
    modülleri sayılır. probe_rate yalnızca bu denemenin sondasıdır; eğitimde
    config.yaml'daki train.drop_path_rate kullanılır.
    """
    try:
        probe = timm.create_model(
            cfg.model.timm_id, pretrained=False, num_classes=num_classes,
            drop_path_rate=probe_rate, **cfg.model.create_kwargs,
        )
    except TypeError as e:
        return {"accepted": False, "probe_rate": probe_rate, "error": f"{type(e).__name__}: {e}",
                "configured_rate": cfg.train.drop_path_rate}
    active = [n for n, mod in probe.named_modules() if isinstance(mod, DropPath) and (mod.drop_prob or 0) > 0]
    del probe
    return {
        "accepted": len(active) > 0,
        "probe_rate": probe_rate,
        "drop_path_modules_active_in_probe": len(active),
        "configured_rate": cfg.train.drop_path_rate,
    }


def all_parameters_trainable(model: nn.Module) -> tuple[bool, list[str]]:
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    return len(frozen) == 0, frozen


def param_groups_for_weight_decay(model: nn.Module, weight_decay: float, exclude_bias_norm: bool) -> list[dict[str, Any]]:
    """2. aşamada optimizer için: bias ve norm parametrelerine weight decay uygulanmaz (ayar)."""
    if not exclude_bias_norm:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": weight_decay}]
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
