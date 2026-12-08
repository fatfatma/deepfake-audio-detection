"""
Veri sağlık kontrolü.  (Sahibi: K1)  — protocols.csv üretildikten sonra bir kez çalıştırın.

    python scripts/check_data.py --index data_index/protocols.csv

Kontroller: kayıt sayıları, dosyalar gerçekten var mı, örnekleme hızı, süre dağılımı,
utt_id tekrarı, splitler arası çakışma, Dataset'ten örnek okuma.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.protocols import summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data_index/protocols.csv")
    ap.add_argument("--n-probe", type=int, default=300, help="split başına süre ölçülecek dosya")
    args = ap.parse_args()

    df = pd.read_csv(args.index, dtype={"utt_id": str, "speaker": str})
    print("=== Kayıt sayıları ===")
    print(summarize(df))

    ok = True
    dup = df.duplicated(subset=["dataset", "utt_id"]).sum()
    print(f"\nTekrarlanan utt_id: {dup}")
    ok &= dup == 0

    for a, b in [("train", "dev"), ("train", "eval"), ("dev", "eval")]:
        inter = set(df[df.split == a].utt_id) & set(df[df.split == b].utt_id)
        print(f"{a} ∩ {b}: {len(inter)} ortak kayıt")
        ok &= len(inter) == 0

    print("\n=== Saldırılar (split bazında) ===")
    for s in ["train", "dev", "eval"]:
        sub = df[(df.split == s) & (df.label == 0)]
        if len(sub):
            print(f"{s:5s}: {sorted(sub.attack.unique())}")

    import soundfile as sf

    print(f"\n=== Ses dosyası kontrolü (split başına {args.n_probe} rastgele dosya) ===")
    rng = np.random.default_rng(0)
    for s, sub in df.groupby("split"):
        idx = rng.choice(len(sub), size=min(args.n_probe, len(sub)), replace=False)
        durs, srs, missing = [], set(), 0
        for p in sub.iloc[idx]["path"]:
            if not Path(p).exists():
                missing += 1
                continue
            info = sf.info(p)
            durs.append(info.duration)
            srs.add(info.samplerate)
        durs = np.array(durs)
        print(f"{s:5s}: eksik={missing}, sr={sorted(srs)}, süre(sn) "
              f"ort={durs.mean():.2f} medyan={np.median(durs):.2f} "
              f"min={durs.min():.2f} max={durs.max():.2f} "
              f"%<4sn={(durs < 4).mean()*100:.0f}")
        ok &= missing == 0

    try:
        from src.data.dataset import AudioDataset

        ds = AudioDataset(df, splits="train", train=True)
        x = ds[0]
        print(f"\nDataset örneği: wave={tuple(x['wave'].shape)} {x['wave'].dtype}, "
              f"label={x['label']}, attack={x['attack']}, utt={x['utt_id']}")
        print(f"class_weights [spoof, bonafide] = {ds.class_weights().tolist()}")
        ok &= tuple(x["wave"].shape) == (64000,)
    except ImportError as e:
        print(f"\n(torch yok, Dataset testi atlandı: {e})")

    print("\nSONUÇ:", "✅ her şey yolunda" if ok else "❌ sorun var, yukarıyı kontrol edin")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()