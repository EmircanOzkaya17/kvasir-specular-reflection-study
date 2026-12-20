"""Model fabrikası: timm.create_model ile deit3_small_patch16_224.fb_in22k_ft_in1k, sınıf sayısına
uyarlanmış başlık (head).

Kural 4: model kimliği aynen korunur. Kimlik timm'de yoksa veya ağırlık yüklenemezse
ModelError fırlatılır; başka modele ya da rastgele başlatmaya kod kendiliğinden geçmez.

DeiT III'e özgü doğrulamalar (check_setup.py çağırır):
  * verify_input_size_fixed: konum gömmeleri 224 px için sabittir. config.yaml'daki input.size,
    modelin patch_embed.img_size ve ağırlık kartının input_size değeriyle aynı olmalıdır; aksi
    halde model kurulmaz (konum gömmesi yeniden boyutlandırması yapılmaz). create_kwargs içinde
    img_size / dynamic_img_size verilmesi de aynı nedenle reddedilir.
  * vit_structure_summary: havuzlama türü (timm varsayılanı: global_pool='token', CLS belirteci),
    belirteç sayısı (14x14 yama + önek belirteçleri), pos_embed/cls_token şekilleri, LayerScale.
  * verify_pretrained_transfer: gövde tensörleri ağırlık kartıyla bit düzeyinde aynı mı,
    sınıflandırıcı (head) yeniden kurulmuş mu.
  * check_drop_path_accepted: drop_path_rate kurucu tarafından kabul ediliyor mu
    (Transformer bloklarında DropPath; oran bloklar boyunca 0'dan doğrusal artar).
  * pretrained_cfg_diff: ağırlık kartı ile config farkları yalnızca raporlanır.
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
    "architecture", "tag", "hf_hub_id", "url", "num_classes", "input_size", "fixed_input_size",
    "test_input_size", "crop_pct", "test_crop_pct", "crop_mode", "interpolation", "mean", "std",
    "pool_size", "first_conv", "classifier", "origin_url", "paper_ids", "license",
)

# create_kwargs ile verilmesi reddedilen anahtarlar: ilk grup açık argüman olarak zaten geçilir
# (çakışma), ikinci grup girdi geometrisini / konum gömmesini değiştirir (modele özgü not).
_RESERVED_CREATE_KWARGS = ("pretrained", "num_classes", "drop_path_rate")
_GEOMETRY_CREATE_KWARGS = ("img_size", "dynamic_img_size", "dynamic_img_pad", "patch_size")

_POOL_DESCRIPTIONS = {
    "token": "CLS (sınıf) belirteci",
    "avg": "yama belirteçlerinin ortalaması",
    "avgmax": "yama belirteçlerinin ortalama+maks",
    "max": "yama belirteçlerinin maks",
    "map": "dikkat havuzlama (attention pool)",
    "": "havuzlama yok",
}


class ModelError(RuntimeError):
    """Model kimliği bulunamadı, ağırlık yüklenemedi, başlık uyarlanamadı veya girdi geometrisi uyuşmadı."""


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
    reserved = [k for k in _RESERVED_CREATE_KWARGS if k in m.create_kwargs]
    geometry = [k for k in _GEOMETRY_CREATE_KWARGS if k in m.create_kwargs]
    if reserved or geometry:
        raise ModelError(
            f"model.create_kwargs içinde izin verilmeyen anahtar(lar): {reserved + geometry}. "
            f"{list(_RESERVED_CREATE_KWARGS)} açık argüman olarak geçilir (num_classes etiket eşlemesinden, "
            f"drop_path_rate train bloğundan); {list(_GEOMETRY_CREATE_KWARGS)} girdi geometrisini / konum "
            "gömmesini değiştirir (girdi 224 px sabittir; konum gömmesi yeniden boyutlandırılmaz)."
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
    size_check = verify_input_size_fixed(model, cfg)
    if not size_check["ok"]:
        raise ModelError(
            "Girdi boyutu / konum gömmesi denetimi başarısız: " + "; ".join(size_check["problems"]) + ". "
            f"input.size={cfg.input.size} modelin sabit çözünürlüğüyle aynı olmalıdır; "
            "konum gömmesi yeniden boyutlandırması yapılmaz (modele özgü kural)."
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
    """Sınıflandırıcı katmanın model içindeki adı (DeiT III: 'head')."""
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


# ---------------------------------------------------------------------------
# DeiT III'e özgü: sabit girdi boyutu / konum gömmesi ve yapı özeti
# ---------------------------------------------------------------------------


def verify_input_size_fixed(model: nn.Module, cfg: Config) -> dict[str, Any]:
    """Girdi çözünürlüğünün modelin sabit konum gömmesiyle uyuştuğunu doğrular.

    Konum gömmeleri 224 px (14x14 yama) için sabittir. input.size bununla aynı değilse model
    kurulmaz; timm'in yeniden boyutlandırma yolları (img_size, dynamic_img_size) kullanılmaz.
    """
    size = cfg.input.size
    pc = dict(getattr(model, "pretrained_cfg", {}) or {})
    pe = getattr(model, "patch_embed", None)
    pos_embed = getattr(model, "pos_embed", None)
    if pe is None or not hasattr(pe, "img_size") or pos_embed is None:
        return {
            "ok": False,
            "applicable": False,
            "problems": [f"model sınıfı {type(model).__name__} patch_embed/pos_embed taşımıyor; "
                         "beklenen timm VisionTransformer"],
        }
    problems: list[str] = []
    img_size = tuple(int(v) for v in pe.img_size)
    pc_input = tuple(pc.get("input_size", ()) or ())
    pc_hw = tuple(int(v) for v in pc_input[1:]) if len(pc_input) == 3 else None
    num_patches = int(pe.num_patches)
    prefix = int(getattr(model, "num_prefix_tokens", 0))
    no_embed_class = bool(getattr(model, "no_embed_class", False))
    pos_len = int(pos_embed.shape[1])
    pos_expected = num_patches + (0 if no_embed_class else prefix)
    dynamic = bool(getattr(model, "dynamic_img_size", False))

    if img_size != (size, size):
        problems.append(f"input.size={size} ama modelin patch_embed.img_size={img_size}")
    if pc_hw is not None and pc_hw != (size, size):
        problems.append(f"input.size={size} ama ağırlık kartı input_size={list(pc_input)}")
    if pos_len != pos_expected:
        extra = "" if no_embed_class else f" + önek {prefix}"
        problems.append(f"pos_embed uzunluğu {pos_len}, beklenen {pos_expected} (yama {num_patches}{extra})")
    if dynamic:
        problems.append("dynamic_img_size=True: konum gömmesi çalışma anında yeniden boyutlandırılır (izin yok)")
    return {
        "ok": not problems,
        "applicable": True,
        "config_input_size": size,
        "model_img_size": list(img_size),
        "pretrained_cfg_input_size": list(pc_input) if pc_input else None,
        "pretrained_cfg_fixed_input_size": pc.get("fixed_input_size"),
        "pos_embed_shape": list(pos_embed.shape),
        "pos_embed_expected_tokens": pos_expected,
        "pos_embed_resampling_needed": bool(problems),
        "dynamic_img_size": dynamic,
        "problems": problems,
    }


def vit_structure_summary(model: nn.Module, cfg: Config) -> dict[str, Any]:
    """Havuzlama türü, belirteç sayısı ve ViT yapısı (yalnızca rapor; timm varsayılanları değiştirilmez)."""
    pe = getattr(model, "patch_embed", None)
    blocks = getattr(model, "blocks", None)
    if pe is None or blocks is None or len(blocks) == 0:
        return {"applicable": False, "model_class": type(model).__name__}
    pool = getattr(model, "global_pool", None)
    prefix = int(getattr(model, "num_prefix_tokens", 0))
    num_patches = int(pe.num_patches)
    first = blocks[0]
    attn = getattr(first, "attn", None)
    ls1 = getattr(first, "ls1", None)
    pos_embed = getattr(model, "pos_embed", None)
    return {
        "applicable": True,
        "model_class": type(model).__name__,
        "global_pool": pool,
        "global_pool_description": _POOL_DESCRIPTIONS.get(pool, "bilinmeyen"),
        "global_pool_is_timm_default": "global_pool" not in cfg.model.create_kwargs,
        "patch_size": [int(v) for v in pe.patch_size],
        "grid_size": [int(v) for v in pe.grid_size],
        "patch_tokens": num_patches,
        "prefix_tokens": prefix,
        "cls_token": getattr(model, "cls_token", None) is not None,
        "dist_token": getattr(model, "dist_token", None) is not None,
        "reg_tokens": int(getattr(model, "num_reg_tokens", 0)),
        "total_tokens": num_patches + prefix,
        "embed_dim": int(getattr(model, "embed_dim", 0)),
        "depth": len(blocks),
        "num_heads": int(getattr(attn, "num_heads", 0)) if attn is not None else None,
        "fused_attn": bool(getattr(attn, "fused_attn", False)) if attn is not None else None,
        "pos_embed_shape": list(pos_embed.shape) if pos_embed is not None else None,
        "no_embed_class": bool(getattr(model, "no_embed_class", False)),
        "layer_scale": type(ls1).__name__ if ls1 is not None else None,
        "final_norm": type(getattr(model, "norm", None)).__name__,
        "fc_norm": type(getattr(model, "fc_norm", None)).__name__,
        "attn_pool": getattr(model, "attn_pool", None) is not None,
        "dynamic_img_size": bool(getattr(model, "dynamic_img_size", False)),
        "no_weight_decay_params": sorted(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else [],
        "input_size_check": verify_input_size_fixed(model, cfg),
    }


# ---------------------------------------------------------------------------
# pretrained_cfg karşılaştırması
# ---------------------------------------------------------------------------


def _close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    try:
        return len(a) == len(b) and all(math.isclose(float(x), float(y), abs_tol=tol) for x, y in zip(a, b))
    except (TypeError, ValueError):
        return False


def pretrained_cfg_diff(model: nn.Module, cfg: Config, our_interpolation: str) -> dict[str, Any]:
    """Ağırlık kartı (pretrained_cfg) ile config arasındaki farklar; yalnızca rapor, değiştirilmez."""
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
    if pc.get("fixed_input_size"):
        notes.append("Ağırlık kartı fixed_input_size=True: konum gömmeleri sabit; girdi boyutu değiştirilmez.")

    return {"differences": differences, "notes": notes, "pretrained_cfg": pretrained_cfg_summary(model)}


# ---------------------------------------------------------------------------
# drop_path_rate kabulü
# ---------------------------------------------------------------------------


def check_drop_path_accepted(cfg: Config, num_classes: int, probe_rate: float = 0.1) -> dict[str, Any]:
    """drop_path_rate'in model tarafından kabul edildiğini doğrular.

    (1) Model sınıfının kurucu imzasında drop_path_rate var mı?
    (2) pretrained=False ile ucuz bir deneme modeli kurulur (CPU) ve drop_prob > 0 olan DropPath
        modülleri sayılır. ViT'te oranlar bloklar boyunca 0 -> drop_path_rate doğrusal artar
        (linspace); ilk blok 0 alır ve Identity olur, dolayısıyla etkin sayı blok sayısının bir eksiğidir.
    probe_rate yalnızca bu denemenin sondasıdır; eğitimde config.yaml'daki train.drop_path_rate kullanılır.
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
    drop_paths = [(n, mod) for n, mod in probe.named_modules() if isinstance(mod, DropPath)]
    active_names = [n for n, mod in drop_paths if (mod.drop_prob or 0) > 0]
    active_rates = sorted({round(float(mod.drop_prob), 6) for n, mod in drop_paths if n in active_names})
    # ViT bloğunda iki DropPath vardır (drop_path1: dikkat dalı, drop_path2: MLP dalı); blok sayısı için
    # modülün üst (blok) adı alınır.
    blocks_active = {n.rsplit(".", 1)[0] for n in active_names}
    if hasattr(probe, "blocks"):
        total_blocks = len(probe.blocks)
    elif hasattr(probe, "stages"):
        total_blocks = sum(len(stage.blocks) for stage in probe.stages)
    else:
        total_blocks = None
    model_class = type(probe).__name__
    del probe
    return {
        "accepted": len(active_names) > 0,
        "model_class": model_class,
        "constructor_accepts_drop_path_rate": in_signature,
        "probe_rate": probe_rate,
        "drop_path_modules_total": len(drop_paths),
        "drop_path_modules_active_in_probe": len(active_names),
        "blocks_with_active_drop_path": len(blocks_active),
        "blocks_total": total_blocks,
        "probe_rate_min_max": [active_rates[0], active_rates[-1]] if active_rates else None,
        "configured_rate": cfg.train.drop_path_rate,
    }


# ---------------------------------------------------------------------------
# Ağırlık aktarımı doğrulaması
# ---------------------------------------------------------------------------


def verify_pretrained_transfer(model: nn.Module, cfg: Config, num_classes: int) -> dict[str, Any]:
    """Gövde ağırlıklarının ağırlık kartından geldiğini, sınıflandırıcının ise yeniden kurulduğunu doğrular.

    Aynı kimlik, ağırlık kartındaki varsayılan sınıf sayısıyla (ImageNet-1k: 1000) ikinci kez kurulur
    (HF önbelleğinden; ek indirme yok) ve iki state_dict karşılaştırılır:
      * sınıflandırıcı (head) dışındaki her tensör bit düzeyinde eşit olmalı -> gövde pretrained
        (pos_embed ve cls_token dahil; şekiller aynı olduğundan yeniden boyutlandırma yoktur);
      * sınıflandırıcı tensörlerinin şekli farklı olmalı -> timm bu durumda ağırlık kartındaki başlığı
        atar ve modelin kendi init'i uygulanır (ViT: trunc_normal(std=0.02) ağırlık, sıfır bias).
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
    head_init_stats = {
        "weight_shape": list(w.shape) if w is not None else None,
        "weight_mean": round(w.detach().float().mean().item(), 6) if w is not None else None,
        "weight_std": round(w.detach().float().std().item(), 6) if w is not None else None,
        "bias_all_zero": bool((b.detach() == 0).all().item()) if b is not None else None,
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
    """2. aşamada optimizer için parametre grupları.

    wd_exclude_bias_norm=true: bias, tek boyutlu parametreler (LayerNorm ağırlık/bias, LayerScale gamma)
    ve timm'in model.no_weight_decay() kümesi (ViT: pos_embed, cls_token) weight decay dışında tutulur
    [VARSAYIM; README -> "Varsayımlar"].
    """
    if not exclude_bias_norm:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": weight_decay}]
    skip = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or name in skip:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
