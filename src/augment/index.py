"""Bozuk set indekslerini başka bir ortamda (Kaggle Dataset olarak eklenince) kullanılabilir yapar.  (K2)"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def rebase_paths(index: "str | Path | pd.DataFrame", root: "str | Path") -> pd.DataFrame:
    """`relpath` kolonunu yeni kök klasörle birleştirip `path` kolonunu yeniden yazar.

    Örnek (Kaggle'da bozuk set Dataset olarak eklendikten sonra):
        df = rebase_paths("/kaggle/input/deepfake-degraded-eval/degraded_index.csv",
                          "/kaggle/input/deepfake-degraded-eval")
        ds = AudioDataset(df[df.condition == "mp3_16"])
    """
    df = index.copy() if isinstance(index, pd.DataFrame) else pd.read_csv(index)
    root = Path(root)
    df["path"] = df["relpath"].map(lambda r: str(root / r))
    return df
