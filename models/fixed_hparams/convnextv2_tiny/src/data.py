"""Veri akışı: etiket eşlemesi, sınıf-klasörü tarama, dönüşümler, Dataset/DataLoader, pHash.

Düzen (data.layout = class_folders):   <bölüm_yolu>/<sınıf_adı>/<görüntü>

Kurallar:
  * Etiket eşlemesi yalnızca original kolun eğitim klasöründeki sınıf adlarından
    (alfabetik sıra) üretilir ve outputs/label_map.json olarak saklanır. Doğrulama, test
    ve processed kolu aynı eşlemeyi kullanır; eşlemede olmayan sınıf -> DataError.
  * Dosya listeleri sıralı tutulur: aynı tohum iki kolda aynı örnek sırasını verir.
  * Kod veriyi yeniden bölmez, dosya taşımaz, silmez; yalnızca okur.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import imagehash
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .config import SPLITS, Config, InputCfg

# Görüntü dosyası tanımı (dosya biçimi kümesi; bir hiperparametre değildir).
IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg")
LABEL_MAP_FILENAME = "label_map.json"


class DataError(RuntimeError):
    """Veri düzeni veya etiket eşlemesi sorunu."""


# ---------------------------------------------------------------------------
# Etiket eşlemesi
# ---------------------------------------------------------------------------


def _is_hidden(p: Path) -> bool:
    return p.name.startswith(".")


def list_class_dirs(split_dir: Path) -> list[Path]:
    """Bölüm klasörünün altındaki sınıf klasörleri, ad sırasına göre (kod noktası sırası)."""
    if not split_dir.is_dir():
        raise DataError(f"Bölüm klasörü bulunamadı: {split_dir}")
    return sorted((p for p in split_dir.iterdir() if p.is_dir() and not _is_hidden(p)), key=lambda p: p.name)


def build_label_map(train_dir: Path) -> dict[str, int]:
    """original kolun eğitim klasöründeki sınıf adları (alfabetik) -> indeks."""
    names = [p.name for p in list_class_dirs(train_dir)]
    if not names:
        raise DataError(f"Eğitim klasöründe sınıf alt klasörü yok: {train_dir}")
    return {name: idx for idx, name in enumerate(names)}


def save_label_map(label_map: dict[str, int], path: Path, source_train_dir: Path) -> Path:
    classes = [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    doc = {
        "classes": classes,
        "class_to_idx": {name: label_map[name] for name in classes},
        "num_classes": len(classes),
        "source_train_dir": str(source_train_dir),
        "layout": "class_folders",
        "order": "alphabetical (codepoint)",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def load_label_map(path: Path) -> dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    class_to_idx = doc.get("class_to_idx")
    if not isinstance(class_to_idx, dict) or not class_to_idx:
        raise DataError(f"Geçersiz etiket eşlemesi dosyası: {path}")
    return {str(k): int(v) for k, v in class_to_idx.items()}


def ensure_label_map(train_dir: Path, path: Path) -> tuple[dict[str, int], bool]:
    """Eşlemeyi eğitim klasöründen üretir; dosya varsa birebir aynı olmasını ister.

    Döndürür: (label_map, yeni_yazıldı_mı)
    """
    built = build_label_map(train_dir)
    if path.exists():
        existing = load_label_map(path)
        if existing != built:
            raise DataError(
                f"Mevcut {path} ile eğitim klasöründen üretilen eşleme farklı.\n"
                f"  dosya : {existing}\n  klasör: {built}\n"
                "Veri yolu değiştiyse eski label_map.json dosyasını bilinçli olarak kaldırın; "
                "önceki çalışmalarla karışmaması için kod bunu kendiliğinden yapmaz."
            )
        return built, False
    save_label_map(built, path, train_dir)
    return built, True


# ---------------------------------------------------------------------------
# Bölüm tarama
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    rel_path: str  # "<sınıf_adı>/<dosya>" (eğik çizgili, kollar arası karşılaştırma için)
    label: int
    class_name: str


@dataclass
class SplitScan:
    split_dir: Path
    samples: list[Sample]
    counts: dict[str, int]  # sınıf adı -> görüntü sayısı (eşlemedeki her sınıf; 0 olabilir)
    missing_classes: list[str] = field(default_factory=list)  # eşlemede var, klasör yok
    skipped_files: int = 0  # görüntü uzantısı taşımayan dosyalar
    skipped_examples: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.samples)

    @property
    def rel_paths(self) -> list[str]:
        return [s.rel_path for s in self.samples]


def scan_split(split_dir: Path, label_map: dict[str, int]) -> SplitScan:
    """Bölüm klasörünü tarar. Eşlemede olmayan sınıf klasörü görülürse DataError."""
    class_dirs = list_class_dirs(split_dir)
    unknown = [p.name for p in class_dirs if p.name not in label_map]
    if unknown:
        raise DataError(
            f"{split_dir} içinde etiket eşlemesinde olmayan sınıf klasörü var: {unknown}. "
            f"Eşleme (original/train): {sorted(label_map)}"
        )
    samples: list[Sample] = []
    counts = {name: 0 for name in label_map}
    skipped = 0
    skipped_examples: list[str] = []
    for cdir in class_dirs:
        label = label_map[cdir.name]
        for p in sorted(cdir.iterdir(), key=lambda q: q.name):
            if not p.is_file() or _is_hidden(p):
                continue
            if p.suffix.lower() not in IMAGE_EXTENSIONS:
                skipped += 1
                if len(skipped_examples) < 5:
                    skipped_examples.append(f"{cdir.name}/{p.name}")
                continue
            samples.append(Sample(rel_path=f"{cdir.name}/{p.name}", label=label, class_name=cdir.name))
            counts[cdir.name] += 1
    samples.sort(key=lambda s: s.rel_path)
    present = {p.name for p in class_dirs}
    missing = [name for name in label_map if name not in present]
    return SplitScan(split_dir=split_dir, samples=samples, counts=counts, missing_classes=missing,
                     skipped_files=skipped, skipped_examples=skipped_examples)


def compare_arms(original: SplitScan, processed: SplitScan, max_examples: int = 10) -> dict[str, Any]:
    """İki kolda aynı göreli dosya yolları var mı? (yalnızca rapor)"""
    a, b = set(original.rel_paths), set(processed.rel_paths)
    only_a = sorted(a - b)
    only_b = sorted(b - a)
    return {
        "identical": not only_a and not only_b,
        "original_total": len(a),
        "processed_total": len(b),
        "missing_in_processed": len(only_a),
        "missing_in_processed_examples": only_a[:max_examples],
        "extra_in_processed": len(only_b),
        "extra_in_processed_examples": only_b[:max_examples],
    }


# ---------------------------------------------------------------------------
# Dönüşümler
# ---------------------------------------------------------------------------


class PadToSquare:
    """Kısa kenarı sabit renkle doldurup kare yapar (input.resize_mode = pad)."""

    def __init__(self, fill: int = 0) -> None:
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        side = max(w, h)
        canvas = Image.new(img.mode, (side, side), self.fill)
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        return canvas

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(fill={self.fill})"


def resize_interpolation_name(input_cfg: InputCfg) -> str:  # noqa: ARG001
    """resize_mode tanımına bağlı interpolasyon adı (pretrained_cfg karşılaştırması için)."""
    return "bicubic"


def build_resize(input_cfg: InputCfg) -> list[Any]:
    size = input_cfg.size
    interp = InterpolationMode.BICUBIC
    if input_cfg.resize_mode == "squash":
        # Kırpmasız, en-boy oranı korunmadan size x size.
        return [transforms.Resize((size, size), interpolation=interp, antialias=True)]
    if input_cfg.resize_mode == "center_crop":
        # Kısa kenar -> size, sonra merkezden size x size kırp (crop_pct = 1.0).
        return [transforms.Resize(size, interpolation=interp, antialias=True), transforms.CenterCrop(size)]
    if input_cfg.resize_mode == "pad":
        # Kare tamamlama (siyah) sonra size x size.
        return [PadToSquare(fill=0), transforms.Resize((size, size), interpolation=interp, antialias=True)]
    raise DataError(f"Desteklenmeyen input.resize_mode: {input_cfg.resize_mode!r}")


def build_transforms(cfg: Config, train: bool) -> transforms.Compose:
    """Eğitim: resize + augment + normalizasyon. Doğrulama/test: resize + normalizasyon."""
    steps: list[Any] = build_resize(cfg.input)
    if train:
        aug = cfg.augment
        if aug.hflip:
            steps.append(transforms.RandomHorizontalFlip(p=0.5))
        if aug.vflip:
            steps.append(transforms.RandomVerticalFlip(p=0.5))
        if aug.rotation_deg > 0:
            steps.append(transforms.RandomRotation(aug.rotation_deg, interpolation=InterpolationMode.BILINEAR, fill=0))
        if aug.color is not None:
            steps.append(transforms.ColorJitter(brightness=aug.color.brightness, contrast=aug.color.contrast,
                                                saturation=aug.color.saturation, hue=aug.color.hue))
        # mixup / cutmix batch düzeyinde uygulanır (eğitim döngüsü, 2. aşama).
    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(mean=list(cfg.input.mean), std=list(cfg.input.std)))
    return transforms.Compose(steps)


# ---------------------------------------------------------------------------
# Dataset / DataLoader
# ---------------------------------------------------------------------------


class ClassFolderDataset(Dataset):
    """Sıralı örnek listesinden görüntü okur. __getitem__ -> (tensor, etiket, indeks)."""

    def __init__(self, root: Path, samples: Sequence[Sample], transform: Any, label_map: dict[str, int]) -> None:
        self.root = Path(root)
        self.samples = list(samples)
        self.transform = transform
        self.label_map = dict(label_map)

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def rel_paths(self) -> list[str]:
        return [s.rel_path for s in self.samples]

    @property
    def targets(self) -> list[int]:
        return [s.label for s in self.samples]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        s = self.samples[index]
        with Image.open(self.root / s.rel_path) as im:
            img = im.convert("RGB")
        x = self.transform(img)
        return x, s.label, index


def build_dataset(cfg: Config, arm: str, split: str, label_map: dict[str, int], *, train: bool,
                  scan: SplitScan | None = None) -> ClassFolderDataset:
    split_dir = cfg.data.split_dir(arm, split)
    if scan is None:
        scan = scan_split(split_dir, label_map)
    return ClassFolderDataset(split_dir, scan.samples, build_transforms(cfg, train=train), label_map)


def seed_worker(worker_id: int) -> None:  # noqa: ARG001
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loader(cfg: Config, dataset: Dataset, *, train: bool, seed: int, device: torch.device,
                 persistent_workers: bool | None = None) -> DataLoader:
    """Tohumlu, sıralı listeden beslenen DataLoader. train=True -> karıştırma açık."""
    g = torch.Generator()
    g.manual_seed(seed)
    nw = cfg.data.num_workers
    if persistent_workers is None:
        persistent_workers = nw > 0
    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=train,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        generator=g,
        worker_init_fn=seed_worker,
        persistent_workers=persistent_workers and nw > 0,
    )


# ---------------------------------------------------------------------------
# pHash ile yakın kopya taraması (yalnızca rapor üretir)
# ---------------------------------------------------------------------------


def compute_phash(path: Path) -> int:
    """64 bitlik pHash (imagehash.phash) -> tam sayı."""
    with Image.open(path) as im:
        h = imagehash.phash(im)
    bits = np.packbits(h.hash.flatten().astype(np.uint8))
    return int.from_bytes(bits.tobytes(), "big")


def phash_paths(paths: Sequence[Path], num_workers: int) -> np.ndarray:
    workers = max(1, int(num_workers))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        values = list(ex.map(compute_phash, paths, chunksize=16))
    return np.array(values, dtype=np.uint64)


_POPCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount(arr: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(arr)
    b = arr.astype(np.uint64).view(np.uint8).reshape(*arr.shape, 8)
    return _POPCOUNT_TABLE[b].sum(axis=-1)


def near_duplicate_pairs(hashes_a: np.ndarray, hashes_b: np.ndarray, max_distance: int,
                         block: int = 512) -> list[tuple[int, int, int]]:
    """Hamming uzaklığı <= max_distance olan (i, j, uzaklık) çiftleri."""
    pairs: list[tuple[int, int, int]] = []
    if len(hashes_a) == 0 or len(hashes_b) == 0:
        return pairs
    b = hashes_b[None, :]
    for start in range(0, len(hashes_a), block):
        a = hashes_a[start:start + block, None]
        d = _popcount(np.bitwise_xor(a, b))
        ii, jj = np.nonzero(d <= max_distance)
        pairs.extend((int(start + i), int(j), int(d[i, j])) for i, j in zip(ii, jj))
    return pairs


def leak_scan(scans: dict[str, SplitScan], max_distance: int, num_workers: int) -> dict[str, Any]:
    """original kolun train/val/test bölümleri arasında pHash yakın kopya taraması.

    Veriye dokunmaz; yalnızca rapor sözlüğü döndürür. Test klasörü burada yalnızca
    dosya listesi ve özet için okunur; modele verilmez.
    """
    hashes: dict[str, np.ndarray] = {}
    for split in SPLITS:
        scan = scans[split]
        hashes[split] = phash_paths([scan.split_dir / s.rel_path for s in scan.samples], num_workers)

    pair_reports: list[dict[str, Any]] = []
    per_pair_counts: dict[str, int] = {}
    for sa, sb in (("train", "val"), ("train", "test"), ("val", "test")):
        pairs = near_duplicate_pairs(hashes[sa], hashes[sb], max_distance)
        per_pair_counts[f"{sa}-{sb}"] = len(pairs)
        for i, j, dist in pairs:
            pair_reports.append({
                "split_a": sa, "path_a": scans[sa].samples[i].rel_path,
                "split_b": sb, "path_b": scans[sb].samples[j].rel_path,
                "distance": dist,
                "same_class": scans[sa].samples[i].label == scans[sb].samples[j].label,
            })
    pair_reports.sort(key=lambda r: (r["distance"], r["split_a"], r["split_b"], r["path_a"], r["path_b"]))
    exact = sum(1 for r in pair_reports if r["distance"] == 0)
    return {
        "method": "imagehash.phash (64 bit), Hamming uzaklığı",
        "max_distance": max_distance,
        "images_hashed": {s: int(len(h)) for s, h in hashes.items()},
        "pairs_total": len(pair_reports),
        "pairs_exact_or_identical_hash": exact,
        "pairs_cross_class": sum(1 for r in pair_reports if not r["same_class"]),
        "pairs_by_splits": per_pair_counts,
        "pairs": pair_reports,
    }
