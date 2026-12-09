"""Bozuk set ve augmented train indekslerini her ortamda (Kaggle Dataset olarak eklenince) kullanılabilir yapar.  (K2)

İndekslerdeki `path` kolonu üretildiği makineye aittir (/kaggle/working/...). Bu modül `relpath`'ten
doğru yolu kendisi kurar ve Dataset kök klasörünü /kaggle/input altında kendisi bulur; kullanıcının
yol bilmesi gerekmez.

Kullanım:
    from src.augment.index import degraded_dataset, augmented_train_dataset

    ds   = degraded_dataset("mp3_16")           # bozuk test, tek koşul
    ds   = degraded_dataset("clean")
    tr   = augmented_train_dataset()            # augmented train (K3/K4)
    # Kaggle dışında ya da birden fazla kopya varsa kökü verin:
    ds   = degraded_dataset("gsm", root="D:/data/asvspoof2019-la-degraded-eval-10k")

DataFrame isteyenler (örn. koşul koşul döngü kuran değerlendirme): load_degraded_index(condition=None)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

DEGRADED_INDEX = "degraded_index.csv"
TRAIN_AUG_INDEX = "train_aug_index.csv"
_SEARCH_DIRS = ("/kaggle/input",)


def find_root(index_name: str, root: "str | Path | None" = None) -> Path:
    """index_name dosyasının bulunduğu klasörü döndürür (root verilmezse /kaggle/input altında arar)."""
    if root is not None:
        root = Path(root)
        if (root / index_name).exists():
            return root
        hits = sorted(root.rglob(index_name))
        if hits:
            return hits[0].parent
        raise FileNotFoundError(f"{root} altında {index_name} bulunamadı")
    for base in _SEARCH_DIRS:
        if Path(base).exists():
            hits = sorted(Path(base).rglob(index_name))
            if hits:
                return hits[0].parent
    raise FileNotFoundError(
        f"{index_name} bulunamadı. Kaggle'da ilgili Dataset'i 'Add Input' ile ekleyin; "
        f"başka ortamda root=... verin."
    )


def rebase_paths(index: "str | Path | pd.DataFrame", root: "str | Path") -> pd.DataFrame:
    """`relpath` kolonunu `root` ile birleştirip `path` kolonunu yeniden yazar."""
    df = index.copy() if isinstance(index, pd.DataFrame) else pd.read_csv(index, dtype={"utt_id": str})
    root = Path(root)
    df["path"] = df["relpath"].map(lambda r: str(root / r))
    return df


def _load(index_name: str, root, condition: Optional[str]) -> pd.DataFrame:
    root = find_root(index_name, root)
    df = rebase_paths(root / index_name, root)
    if condition is not None:
        if "condition" not in df.columns:
            raise ValueError(f"{index_name} içinde 'condition' kolonu yok")
        have = sorted(df["condition"].unique())
        if condition not in have:
            raise ValueError(f"koşul {condition!r} yok; mevcut koşullar: {have}")
        df = df[df["condition"] == condition].reset_index(drop=True)
    first = Path(df["path"].iloc[0])
    if not first.exists():
        raise FileNotFoundError(f"{first} yok; Dataset klasör yapısını kontrol edin (kök: {root})")
    return df


def load_degraded_index(condition: Optional[str] = None, root: "str | Path | None" = None) -> pd.DataFrame:
    """Bozuk test indeksi (yolları düzeltilmiş). condition verilirse yalnızca o koşul."""
    return _load(DEGRADED_INDEX, root, condition)


def load_train_aug_index(root: "str | Path | None" = None) -> pd.DataFrame:
    return _load(TRAIN_AUG_INDEX, root, None)


def degraded_dataset(condition: str, root: "str | Path | None" = None, **kwargs):
    """Tek bir bozulma koşulu için AudioDataset (eval davranışı: baştan 4 sn)."""
    from src.data.dataset import AudioDataset

    return AudioDataset(load_degraded_index(condition, root), **kwargs)


def augmented_train_dataset(root: "str | Path | None" = None, **kwargs):
    """Augmented train için AudioDataset. Embedding/Log-Mel çıkarırken train=False (varsayılan) kullanın."""
    from src.data.dataset import AudioDataset

    return AudioDataset(load_train_aug_index(root), **kwargs)
