"""Model fabrikası: timm.create_model ile resnet18.a1_in1k, sınıf sayısına uyarlanmış başlık (fc).

Kural 4: model kimliği aynen korunur. Kimlik timm'de yoksa veya ağırlık yüklenemezse
ModelError fırlatılır; başka modele ya da rastgele başlatmaya kod kendiliğinden geçmez.
Ağırlıklar Hugging Face Hub'daki "timm/resnet18.a1_in1k" deposundan gelir (aşama 1 ile aynı).

Bu dosya modele özgüdür (paylaşılan dosyalardan değildir). ResNet-18'e özgü doğrulamalar
(check_setup.py çağırır):
  * verify_pretrained_transfer: gövde tensörleri (BatchNorm koşu istatistikleri dahil) ağırlık kartıyla
    bit düzeyinde aynı mı, sınıflandırıcı (fc) 8 sınıfa göre yeniden kurulmuş mu.
  * check_drop_path_accepted: drop_path_rate kurucu tarafından kabul ediliyor mu (timm ResNet
    BasicBlock'larında DropPath). Aşama 2'de arama uzayının üst sınırıyla da denenir.
  * drop_path_stats: kurulmuş modeldeki etkin DropPath modülleri ve en büyük drop_prob.
"""

from __future__ import annotations

import inspect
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
    """Sınıflandırıcı katmanın model içindeki adı (ResNet: 'fc')."""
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
        return len(a) == len(b) and all(math.isclose(float(x), float(y), abs_tol=tol) for x, y in zip(a, b))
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


def _resnet_blocks_total(model: nn.Module) -> int | None:
    """timm ResNet'te layer1..layer4 altındaki blok sayısı (ResNet-18: 2+2+2+2 = 8)."""
    layers = [getattr(model, f"layer{i}", None) for i in range(1, 5)]
    if any(layer is None for layer in layers):
        return None
    return sum(len(layer) for layer in layers)


def drop_path_stats(model: nn.Module) -> dict[str, Any]:
    """Kurulmuş modelde drop_prob > 0 olan DropPath modülleri ve en büyük drop_prob değeri."""
    probs = [float(mod.drop_prob or 0.0) for mod in model.modules() if isinstance(mod, DropPath)]
    active = [x for x in probs if x > 0]
    return {
        "drop_path_modules": len(probs),
        "drop_path_modules_active": len(active),
        "max_drop_prob": max(active) if active else 0.0,
        "blocks_total": _resnet_blocks_total(model),
    }


def check_drop_path_accepted(cfg: Config, num_classes: int, probe_rate: float = 0.1) -> dict[str, Any]:
    """drop_path_rate'in model tarafından kabul edildiğini doğrular.

    (1) Model sınıfının kurucu imzasında drop_path_rate var mı?
    (2) pretrained=False ile ucuz bir deneme modeli kurulur (CPU) ve drop_prob > 0 olan DropPath
        modülleri sayılır. timm ResNet'te oran bloklar boyunca 0 -> drop_path_rate doğrusal artar; ilk blok
        0 alır ve DropPath kurulmaz, dolayısıyla etkin sayı blok sayısının bir eksiğidir (ResNet-18: 7/8) ve
        en büyük drop_prob son bloğunkidir (= probe_rate).
    probe_rate yalnızca bu denemenin sondasıdır; eğitimde train.drop_path_rate (aşama 2'de aranan değer) kullanılır.
    """
    try:
        probe = timm.create_model(
            cfg.model.timm_id, pretrained=False, num_classes=num_classes,
            drop_path_rate=probe_rate, **cfg.model.create_kwargs,
        )
    except TypeError as e:
        return {"accepted": False, "probe_rate": probe_rate, "error": f"{type(e).__name__}: {e}",
                "configured_rate": cfg.train.drop_path_rate}
    try:
        init_params = inspect.signature(type(probe).__init__).parameters
        in_signature = "drop_path_rate" in init_params
    except (TypeError, ValueError):
        in_signature = None
    stats = drop_path_stats(probe)
    model_class = type(probe).__name__
    del probe
    return {
        "accepted": stats["drop_path_modules_active"] > 0,
        "model_class": model_class,
        "constructor_accepts_drop_path_rate": in_signature,
        "probe_rate": probe_rate,
        "drop_path_modules_active_in_probe": stats["drop_path_modules_active"],
        "max_drop_prob_in_probe": stats["max_drop_prob"],
        "max_drop_prob_matches_probe_rate": math.isclose(stats["max_drop_prob"], probe_rate, rel_tol=1e-9, abs_tol=1e-12),
        "blocks_total": stats["blocks_total"],
        "configured_rate": cfg.train.drop_path_rate,
    }


def verify_pretrained_transfer(model: nn.Module, cfg: Config, num_classes: int) -> dict[str, Any]:
    """Gövde ağırlıklarının ağırlık kartından geldiğini, sınıflandırıcının ise yeniden kurulduğunu doğrular.

    Aynı kimlik, ağırlık kartındaki varsayılan sınıf sayısıyla (ImageNet-1k: 1000) ikinci kez kurulur
    (HF önbelleğinden; ek indirme yok) ve iki state_dict karşılaştırılır:
      * sınıflandırıcı (fc) dışındaki her tensör (BatchNorm running_mean/var dahil) bit düzeyinde eşit
        olmalı -> gövde pretrained;
      * sınıflandırıcı tensörlerinin şekli farklı olmalı -> timm bu durumda ağırlık kartındaki fc'yi atar ve
        modelin kendi başlatması kalır (timm ResNet fc'ye özel init uygulamaz: PyTorch nn.Linear varsayılanı,
        ağırlık ve bias U(-1/sqrt(512), 1/sqrt(512)); bias sıfır değildir).
    Model bu çağrıda CPU'da olmalıdır (check_setup.py bunu cihaza taşımadan önce yapar).
    """
    clf_name = classifier_name(model)
    clf_prefix = clf_name + "."
    try:
        ref = timm.create_model(cfg.model.timm_id, pretrained=True, **cfg.model.create_kwargs)
    except Exception as e:  # noqa: BLE001
        raise ModelError(
            f"Referans model (ağırlık kartı sınıf sayısıyla) kurulamadı: {type(e).__name__}: {e}"
        ) from e
    ref_num_classes = getattr(ref.get_classifier(), "out_features", None)
    ref_sd = {k: v.detach().cpu() for k, v in ref.state_dict().items()}
    del ref
    model_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    body_keys = [k for k in model_sd if not k.startswith(clf_prefix)]
    missing_in_ref = [k for k in body_keys if k not in ref_sd]
    extra_in_ref = [k for k in ref_sd if not k.startswith(clf_prefix) and k not in model_sd]
    mismatched: list[str] = []
    compared = 0
    for k in body_keys:
        if k not in ref_sd:
            continue
        compared += 1
        a, b = model_sd[k], ref_sd[k]
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
            mismatched.append(k)
    body_identical = not missing_in_ref and not extra_in_ref and not mismatched

    head_keys = [k for k in model_sd if k.startswith(clf_prefix)]
    head_tensors = {
        k: {"model": list(model_sd[k].shape), "pretrained_cfg": (list(ref_sd[k].shape) if k in ref_sd else None)}
        for k in head_keys
    }
    head_shapes_differ = bool(head_keys) and all(
        k in ref_sd and tuple(model_sd[k].shape) != tuple(ref_sd[k].shape) for k in head_keys
    )
    clf = model.get_classifier()
    w = getattr(clf, "weight", None)
    b = getattr(clf, "bias", None)
    in_features = getattr(clf, "in_features", None)
    bound = (1.0 / math.sqrt(in_features)) if in_features else None
    head_init_stats = {
        "weight_shape": list(w.shape) if w is not None else None,
        "weight_mean": round(w.detach().float().mean().item(), 6) if w is not None else None,
        "weight_std": round(w.detach().float().std().item(), 6) if w is not None else None,
        "weight_abs_max": round(w.detach().float().abs().max().item(), 6) if w is not None else None,
        "bias_all_zero": bool((b.detach() == 0).all().item()) if b is not None else None,
        "default_linear_init_bound": round(bound, 6) if bound is not None else None,
    }
    head_reinitialized = head_shapes_differ and (num_classes != ref_num_classes)

    notes: list[str] = []
    problems: list[str] = []
    if num_classes == ref_num_classes:
        notes.append(
            f"Sınıf sayısı ağırlık kartıyla aynı ({num_classes}); timm bu durumda pretrained başlığı korur, "
            "başlık yeniden kurulmaz."
        )
    if not body_identical:
        problems.append(
            f"gövde ağırlıkları ağırlık kartıyla aynı değil (uyuşmayan {len(mismatched)}, "
            f"referansta olmayan {len(missing_in_ref)}, modelde olmayan {len(extra_in_ref)})"
        )
    if not head_reinitialized:
        problems.append("sınıflandırıcı yeniden kurulmuş görünmüyor (şekil ağırlık kartıyla aynı)")

    return {
        "classifier_layer": clf_name,
        "reference_num_classes": ref_num_classes,
        "task_num_classes": num_classes,
        "body_tensors_compared": compared,
        "body_tensors_mismatched": mismatched[:20],
        "body_tensors_missing_in_reference": missing_in_ref[:20],
        "body_tensors_extra_in_reference": extra_in_ref[:20],
        "body_identical_to_pretrained": body_identical,
        "head_tensors": head_tensors,
        "head_init_stats": head_init_stats,
        "head_reinitialized": head_reinitialized,
        "notes": notes,
        "problems": problems,
        "ok": not problems,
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
