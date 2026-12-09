"""
Augmentation'lı train kopyasını üretir.  (Sahibi: K2)

    python scripts/make_augmented_train.py --index data_index/protocols.csv \
        --out-dir /kaggle/working/train_aug --workers 4

Her train sesi: ilk 4 sn (temiz train embedding'leriyle AYNI segment) -> %50 codec / %50 gürültü
(parametreler rastgele, utt_id+seed'den deterministik) -> 16-bit FLAC.
Çıktı: <out-dir>/<utt_id>.flac ve <out-dir>/train_aug_index.csv (protocols kolonları + relpath, aug).
utt_id'ler temiz train ile AYNIDIR; birleştirmeyi (utt_id, split) üzerinden yapın.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import soundfile as sf

from src.augment.conditions import RandomAugment, rng_for
from src.data.dataset import MAX_LEN, SAMPLE_RATE, fix_length, load_audio

_STATE: dict = {}


def _init(seed, out_dir):
    _STATE["aug"] = RandomAugment(seed)
    _STATE["seed"] = seed
    _STATE["out"] = Path(out_dir)


def _work(row):
    utt_id, src, label, attack, split, speaker, dataset = row
    wave = fix_length(load_audio(src), MAX_LEN, random_crop=False)
    degraded, detail = _STATE["aug"].apply(wave, rng_for(utt_id, _STATE["seed"]))
    rel = f"{utt_id}.flac"
    dst = _STATE["out"] / rel
    if not dst.exists():
        peak = float(abs(degraded).max())
        if peak > 0.99:
            degraded = degraded * (0.99 / peak)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), degraded, SAMPLE_RATE, subtype="PCM_16", format="FLAC")
    return (utt_id, str(dst), label, attack, split, speaker, dataset, rel, detail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data_index/protocols.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.index, dtype={"utt_id": str})
    df = df[df["split"] == "train"].sort_values("utt_id")
    if args.limit:
        df = df.head(args.limit)
    print(f"{len(df):,} train sesi")

    rows = df[["utt_id", "path", "label", "attack", "split", "speaker", "dataset"]].itertuples(index=False, name=None)
    with Pool(args.workers, initializer=_init, initargs=(args.seed, args.out_dir)) as pool:
        try:
            from tqdm import tqdm
            res = list(tqdm(pool.imap(_work, rows, chunksize=32), total=len(df)))
        except ImportError:
            res = list(pool.imap(_work, rows, chunksize=32))

    cols = ["utt_id", "path", "label", "attack", "split", "speaker", "dataset", "relpath", "aug"]
    idx = pd.DataFrame(res, columns=cols)
    out_csv = Path(args.out_dir) / "train_aug_index.csv"
    idx.to_csv(out_csv, index=False)
    print(f"\n{len(idx):,} kayıt -> {out_csv}")
    print(idx["aug"].str.split("@").str[0].value_counts().to_string())


if __name__ == "__main__":
    main()
