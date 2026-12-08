"""
Öznitelikleri bir kez hesaplayıp diske yazar (memmap .npy + sıra indeksi).  (Sahibi: K1)

Kullanım (Kaggle):
    python -m src.data.cache_features --index data_index/protocols.csv \
        --split train --out-dir /kaggle/working/cache/logmel --feature logmel

Çıktılar:
    <out-dir>/<split>_logmel.npy   float16, şekil [N, 80, 401]
    <out-dir>/<split>_index.csv    satır sırası .npy ile birebir aynı

Boyut tahmini (float16): train ~1.6 GB, dev ~1.6 GB, eval ~4.6 GB, itw ~2 GB.
Değerlendirme gibi deterministik olsun diye her sesin baştan 4 sn'si alınır.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import AudioDataset
from src.features.logmel import get_feature_fn


def _collate(batch):
    return (
        torch.stack([b["wave"] for b in batch]),
        [b["utt_id"] for b in batch],
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data_index/protocols.csv")
    ap.add_argument("--split", required=True, help="train | dev | eval | itw")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--feature", default="logmel")
    ap.add_argument("--utt-ids", default=None, help="opsiyonel: sadece bu kimlikler (txt)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--limit", type=int, default=None, help="hızlı deneme için ilk N kayıt")
    args = ap.parse_args(argv)

    ds = AudioDataset(args.index, splits=args.split, train=False, utt_ids=args.utt_ids)
    if args.limit:
        ds.df = ds.df.iloc[: args.limit].reset_index(drop=True)
        ds._paths, ds._labels = ds._paths[: args.limit], ds._labels[: args.limit]
        ds._attacks, ds._utts = ds._attacks[: args.limit], ds._utts[: args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_fn = get_feature_fn(args.feature).to(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # çıktı şeklini bir örnekle öğren
    probe = feat_fn(ds[0]["wave"].unsqueeze(0).to(device))
    feat_shape = tuple(probe.shape[1:])
    n = len(ds)
    npy_path = out_dir / f"{args.split}_{args.feature}.npy"
    arr = np.lib.format.open_memmap(npy_path, mode="w+", dtype=args.dtype, shape=(n, *feat_shape))
    print(f"{n:,} kayıt, öznitelik şekli {feat_shape}, cihaz={device} -> {npy_path}")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=_collate)
    pos, t0 = 0, time.time()
    utt_order = []
    for i, (wave, utts) in enumerate(loader):
        feats = feat_fn(wave.to(device)).cpu().numpy().astype(args.dtype)
        arr[pos : pos + len(feats)] = feats
        utt_order.extend(utts)
        pos += len(feats)
        if i % 50 == 0:
            el = time.time() - t0
            eta = el / max(pos, 1) * (n - pos)
            print(f"  {pos:,}/{n:,}  geçen {el/60:.1f} dk  kalan ~{eta/60:.1f} dk", flush=True)
    arr.flush()
    assert pos == n and utt_order == ds._utts, "sıra bozuldu!"

    ds.df.to_csv(out_dir / f"{args.split}_index.csv", index=False)
    print(f"Bitti: {(time.time()-t0)/60:.1f} dk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
