"""
Bozulmuş test setlerini üretir: alt küme x 8 koşul.  (Sahibi: K2)

    python scripts/make_degraded_sets.py --index data_index/protocols.csv \
        --subset configs/eval_subset_10k.txt --out-dir /kaggle/working/degraded_eval --workers 4

Her ses: yükle -> ilk 4 sn (deterministik, Dataset'in eval davranışıyla aynı) -> bozulma -> 16-bit FLAC.
Çıktı:
    <out-dir>/<koşul>/<utt_id>.flac
    <out-dir>/degraded_index.csv   (protocols kolonları + relpath, condition, detail)
Kesilirse yeniden çalıştırın: var olan dosyalar atlanır (Kaggle oturumu için önemli).
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import soundfile as sf

from src.augment.conditions import get_conditions, rng_for
from src.data.dataset import MAX_LEN, SAMPLE_RATE, fix_length, load_audio

_STATE: dict = {}


def _init(conditions_names, phone, seed, out_dir):
    _STATE["conds"] = {k: v for k, v in get_conditions(phone).items() if k in conditions_names}
    _STATE["seed"] = seed
    _STATE["out"] = Path(out_dir)


def _save(path: Path, wave: np.ndarray):
    peak = float(np.max(np.abs(wave))) if len(wave) else 0.0
    if peak > 0.99:                       # kırpma yerine ölçekle: SNR korunur
        wave = wave * (0.99 / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, SAMPLE_RATE, subtype="PCM_16", format="FLAC")


def _work(row):
    utt_id, src, label, attack, split, speaker, dataset = row
    wave = fix_length(load_audio(src), MAX_LEN, random_crop=False)
    out = []
    for name, fn in _STATE["conds"].items():
        rel = f"{name}/{utt_id}.flac"
        dst = _STATE["out"] / rel
        rng = rng_for(f"{utt_id}|{name}", _STATE["seed"])
        # clean dahil hepsi yeniden hesaplanır ki detail kolonu her zaman dolu olsun
        degraded, detail = fn(wave, rng)
        if not dst.exists():
            _save(dst, degraded)
        out.append((utt_id, str(dst), label, attack, split, speaker, dataset, rel, name, detail))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data_index/protocols.csv")
    ap.add_argument("--subset", default="configs/eval_subset_10k.txt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conditions", nargs="*", default=None, help="boşsa hepsi")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="hızlı deneme için ilk N ses")
    args = ap.parse_args()

    keep = {l.strip() for l in Path(args.subset).read_text().splitlines() if l.strip()}
    df = pd.read_csv(args.index, dtype={"utt_id": str})
    df = df[(df["split"] == "eval") & df["utt_id"].isin(keep)].sort_values("utt_id")
    if args.limit:
        df = df.head(args.limit)
    if len(df) != len(keep) and not args.limit:
        print(f"UYARI: alt kümede {len(keep):,} kimlik var, indekste {len(df):,} bulundu")

    all_conds = get_conditions()
    names = args.conditions or list(all_conds)
    unknown = set(names) - set(all_conds)
    if unknown:
        raise SystemExit(f"bilinmeyen koşul: {sorted(unknown)}; geçerli: {list(all_conds)}")
    print(f"{len(df):,} ses x {len(names)} koşul: {names}")

    rows = df[["utt_id", "path", "label", "attack", "split", "speaker", "dataset"]].itertuples(index=False, name=None)
    result = []
    with Pool(args.workers, initializer=_init, initargs=(names, "auto", args.seed, args.out_dir)) as pool:
        try:
            from tqdm import tqdm
            it = tqdm(pool.imap(_work, rows, chunksize=16), total=len(df))
        except ImportError:
            it = pool.imap(_work, rows, chunksize=16)
        for r in it:
            result.extend(r)

    cols = ["utt_id", "path", "label", "attack", "split", "speaker", "dataset", "relpath", "condition", "detail"]
    idx = pd.DataFrame(result, columns=cols)
    out_csv = Path(args.out_dir) / "degraded_index.csv"
    idx.to_csv(out_csv, index=False)
    print(f"\n{len(idx):,} kayıt -> {out_csv}")
    print(idx.groupby("condition").size().to_string())


if __name__ == "__main__":
    main()
