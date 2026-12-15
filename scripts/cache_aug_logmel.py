"""
Elif'in augmented train setinin (K2) Log-Mel önbelleğini çıkarır.  (K3)

K1'in src/data/cache_features.py dosyası yalnızca data_index/protocols.csv içindeki split'leri
okur; augmented set ayrı bir indekste (train_aug_index.csv) durduğu için burada
src.augment.index.augmented_train_dataset() ile okunur. Log-Mel ayarları ve çıktı biçimi
K1'inkiyle aynıdır (float16, [N, 80, 401]), böylece CachedFeatureDataset doğrudan okur.

Kullanım (Kaggle; asvspoof2019-la-train-aug Dataset'i Input olarak ekli olmalı):
    python -m scripts.cache_aug_logmel --out-dir /kaggle/working/cache/logmel
    python -m scripts.cache_aug_logmel --out-dir /tmp/x --limit 200      # hızlı deneme

Çıktılar:
    <out-dir>/train_aug_logmel.npy   float16, [25380, 80, 401]  (~1.6 GB)
    <out-dir>/train_aug_index.csv    satır sırası .npy ile birebir aynı
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.augment.index import augmented_train_dataset
from src.features.logmel import get_feature_fn

SPLIT = "train_aug"


def _collate(batch):
    return torch.stack([b["wave"] for b in batch]), [b["utt_id"] for b in batch]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--root", default=None, help="augmented Dataset kökü (verilmezse /kaggle/input altında aranır)")
    ap.add_argument("--feature", default="logmel")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="hızlı deneme için ilk N kayıt")
    args = ap.parse_args(argv)

    ds = augmented_train_dataset(root=args.root, train=False)  # train=False: baştan 4 sn
    if args.limit:
        ds.df = ds.df.iloc[: args.limit].reset_index(drop=True)
        ds._paths, ds._labels = ds._paths[: args.limit], ds._labels[: args.limit]
        ds._attacks, ds._utts = ds._attacks[: args.limit], ds._utts[: args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_fn = get_feature_fn(args.feature).to(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    probe = feat_fn(ds[0]["wave"].unsqueeze(0).to(device))
    feat_shape = tuple(probe.shape[1:])
    n = len(ds)
    npy_path = out_dir / f"{SPLIT}_{args.feature}.npy"
    arr = np.lib.format.open_memmap(npy_path, mode="w+", dtype="float16", shape=(n, *feat_shape))
    print(f"{n:,} kayıt, öznitelik şekli {feat_shape}, cihaz={device} -> {npy_path}", flush=True)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=_collate)
    pos, t0, order = 0, time.time(), []
    for i, (wave, utts) in enumerate(loader):
        feats = feat_fn(wave.to(device)).cpu().numpy().astype("float16")
        arr[pos: pos + len(feats)] = feats
        order.extend(utts)
        pos += len(feats)
        if i % 50 == 0:
            el = time.time() - t0
            print(f"  {pos:,}/{n:,}  geçen {el / 60:.1f} dk  kalan ~{el / max(pos, 1) * (n - pos) / 60:.1f} dk", flush=True)
    arr.flush()
    assert pos == n and order == ds._utts, "sıra bozuldu!"

    ds.df.to_csv(out_dir / f"{SPLIT}_index.csv", index=False)
    print(f"Bitti: {(time.time() - t0) / 60:.1f} dk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
