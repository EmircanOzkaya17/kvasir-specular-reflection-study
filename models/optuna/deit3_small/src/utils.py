"""Ortak yardımcılar: tohumlama, cihaz, AMP veri türü, JSON yazma, loglama.

Hiçbir değer burada sabitlenmez; bütün ayarlar config.yaml'dan (src.config) gelir.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

LOGGER_NAME = "kvasir_optuna"


class RuntimeSetupError(RuntimeError):
    """İstenen cihaz veya hassasiyet bu makinede kullanılamıyor."""


# ---------------------------------------------------------------------------
# Loglama / konsol
# ---------------------------------------------------------------------------


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Konsola UTF-8 güvenli, sade biçimli log."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    # Ağ kütüphanelerinin istek başına INFO logları raporu boğmasın (hatalar görünür kalır).
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger(LOGGER_NAME)


# ---------------------------------------------------------------------------
# Tekrarlanabilirlik
# ---------------------------------------------------------------------------


def set_seed(seed: int, deterministic: bool) -> None:
    """Python, NumPy, PyTorch ve CUDA tohumlarını ayarlar.

    deterministic=True iken cuDNN deterministik kipe alınır, benchmark kapatılır ve
    torch.use_deterministic_algorithms(True, warn_only=True) etkinleşir. warn_only:
    deterministik çekirdeği olmayan bir işlem hata vermez, bir kez uyarı yazar
    (ör. deterministik sürümü olmayan bazı CUDA çekirdekleri).
    Bit düzeyinde eşitlik garanti edilmez; README -> "Varsayımlar".
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # cuBLAS için gereken ortam değişkeni CUDA başlatılmadan önce konmalı.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# Cihaz ve hassasiyet (sessiz geri düşüş yok)
# ---------------------------------------------------------------------------


def resolve_device(device_str: str) -> torch.device:
    """config.yaml -> runtime.device. CUDA istenip bulunamazsa hata verir."""
    if device_str.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeSetupError(
                f"runtime.device={device_str!r} istendi ama torch.cuda.is_available() False. "
                "CUDA'lı PyTorch kurulumunu ve sürücüyü kontrol edin; CPU'ya geçmek için "
                "config.yaml'da runtime.device: cpu yazın (açık karar)."
            )
        dev = torch.device(device_str)
        idx = dev.index if dev.index is not None else 0
        if idx >= torch.cuda.device_count():
            raise RuntimeSetupError(
                f"runtime.device={device_str!r} ama yalnızca {torch.cuda.device_count()} CUDA cihazı var."
            )
        return dev
    if device_str == "cpu":
        return torch.device("cpu")
    raise RuntimeSetupError(f"Bilinmeyen runtime.device: {device_str!r}")


def resolve_amp_dtype(amp_dtype: str, device: torch.device) -> torch.dtype | None:
    """train.amp_dtype -> torch dtype (None = autocast kapalı). Desteklenmiyorsa hata."""
    if amp_dtype == "none":
        return None
    if amp_dtype == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeSetupError(
                "train.amp_dtype=bf16 istendi ama bu GPU bf16 desteklemiyor. "
                "fp16 veya none seçimi config.yaml'da açıkça yapılmalıdır."
            )
        return torch.bfloat16
    if amp_dtype == "fp16":
        if device.type != "cuda":
            raise RuntimeSetupError("train.amp_dtype=fp16 yalnızca CUDA'da desteklenir.")
        return torch.float16
    raise RuntimeSetupError(f"Bilinmeyen train.amp_dtype: {amp_dtype!r}")


def device_description(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {"device": str(device), "type": device.type}
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update(
            name=props.name,
            total_memory_gb=round(props.total_memory / 1e9, 2),
            capability=f"{props.major}.{props.minor}",
            bf16_supported=bool(torch.cuda.is_bf16_supported()),
            cuda_runtime=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
    return info


# ---------------------------------------------------------------------------
# Dosya yardımcıları
# ---------------------------------------------------------------------------


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_jsonable(obj: Any) -> Any:
    """Path, tuple, set, numpy ve torch türlerini JSON/YAML'a uygun hale getirir."""
    if isinstance(obj, str):
        return str(obj)  # str alt sınıfları (ör. torch.torch_version.TorchVersion) düz metne
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.dtype):
        return str(obj)
    if isinstance(obj, torch.Size):
        return list(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def write_json(path: Path, data: Any) -> Path:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_version(module_name: str) -> str | None:
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", None)
    except Exception:  # noqa: BLE001
        return None


def environment_summary() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": str(torch.__version__),
        "torchvision": _safe_version("torchvision"),
        "timm": _safe_version("timm"),
        "sklearn": _safe_version("sklearn"),
        "imagehash": _safe_version("imagehash"),
        "yaml": _safe_version("yaml"),
        "optuna": _safe_version("optuna"),
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
