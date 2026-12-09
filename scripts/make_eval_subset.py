"""
Bozulma testi için sabit seed'li, tabakalı alt küme.  (Sahibi: K2)

    python scripts/make_eval_subset.py --index data_index/protocols.csv \
        --out configs/eval_subset_10k.txt --seed 42

Seçim: eval split'inden
    - n_bonafide gerçek ses (varsayılan 2000)
    - n_spoof sahte ses (varsayılan 8000), A07-A19 arasında saldırı büyüklüğüyle ORANTILI
      (en büyük kalan yöntemi ile tam toplama yuvarlanır)
Çıktı: her satırda bir utt_id (sıralı). AudioDataset(utt_ids=<bu dosya>) doğrudan okur.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def allocate(counts: pd.Series, total: int) -> pd.Series:
    """Orantılı pay dağıtımı (largest remainder); hiçbir grup mevcut sayısını aşmaz."""
    exact = counts / counts.sum() * total
    base = np.floor(exact).astype(int)
    rest = total - int(base.sum())
    order = (exact - base).sort_values(ascending=False).index
    for k in order[:rest]:
        base[k] += 1
    return base.clip(upper=counts)


def make_subset(df: pd.DataFrame, n_bonafide: int, n_spoof: int, seed: int) -> pd.DataFrame:
    ev = df[df["split"] == "eval"].sort_values("utt_id").reset_index(drop=True)
    if ev.empty:
        raise ValueError("indekste eval kaydı yok")
    rng = np.random.default_rng(seed)

    bona = ev[ev["label"] == 1]
    spoof = ev[ev["label"] == 0]
    parts = [bona.iloc[np.sort(rng.choice(len(bona), size=min(n_bonafide, len(bona)), replace=False))]]

    counts = spoof["attack"].value_counts().sort_index()
    quota = allocate(counts, n_spoof)
    for attack, k in quota.items():
        grp = spoof[spoof["attack"] == attack]
        parts.append(grp.iloc[np.sort(rng.choice(len(grp), size=int(k), replace=False))])
    return pd.concat(parts).sort_values("utt_id").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data_index/protocols.csv")
    ap.add_argument("--out", default="configs/eval_subset_10k.txt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bonafide", type=int, default=2000)
    ap.add_argument("--n-spoof", type=int, default=8000)
    args = ap.parse_args()

    sub = make_subset(pd.read_csv(args.index, dtype={"utt_id": str}), args.n_bonafide, args.n_spoof, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sub["utt_id"]) + "\n")

    print(f"{len(sub):,} utt_id -> {out}  (seed={args.seed})")
    print(sub["attack"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
