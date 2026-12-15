"""K4 SSL head checkpoint'ini embedding setlerinde değerlendirir (EER, AUC).

Örnek:
  python scripts/eval_ssl.py --ckpt checkpoints/wav2vec2_clean_seed1.pt \
      --cache-dir /kaggle/input/ssl-embeddings-wav2vec2 --name wav2vec2 \
      --sets eval itw deg_clean deg_mp3_16 deg_gsm --out results/w2v_clean_seed1.csv

Skor = logit[1] - logit[0]  (bonafide=1 pozitif sınıf).
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.ssl_head import build_ssl_head


def compute_eer(labels, scores):
    """EER: yanlış kabul = yanlış red olduğu eşik. labels: 1=bonafide."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores)                 # skora göre azalan
    l = labels[order]
    n_pos, n_neg = l.sum(), len(l) - l.sum()
    tp = np.cumsum(l)                           # eşiği aşağı çektikçe kabul edilen bonafide
    fp = np.cumsum(1 - l)                       # kabul edilen spoof
    frr = 1 - tp / n_pos
    far = fp / n_neg
    i = np.argmin(np.abs(frr - far))
    return float((frr[i] + far[i]) / 2)


def compute_auc(labels, scores):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, scores))


@torch.no_grad()
def score_set(model, cache_dir, name, split, device, bs=512):
    emb = np.load(os.path.join(cache_dir, f"{split}_{name}.npy"), mmap_mode="r")
    idx = pd.read_csv(os.path.join(cache_dir, f"{split}_index.csv"))
    out = []
    for i in range(0, len(emb), bs):
        x = torch.from_numpy(np.asarray(emb[i:i + bs])).to(device)
        lg = model(x)
        out.append((lg[:, 1] - lg[:, 0]).float().cpu().numpy())
    return idx, np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--name", required=True, help="wav2vec2 | hubert | wavlm")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_ssl_head(**ck["cfg"]["model"].get("args", {}))
    model.load_state_dict(ck["model"])
    model.to(device).eval()

    rows = []
    for s in a.sets:
        idx, sc = score_set(model, a.cache_dir, a.name, s, device)
        y = idx["label"].values
        row = {"ckpt": os.path.basename(a.ckpt), "set": s, "n": len(y),
               "eer_pct": 100 * compute_eer(y, sc), "auc": compute_auc(y, sc)}
        rows.append(row)
        print(f"{s:14s} n={len(y):6d}  EER={row['eer_pct']:.2f}%  AUC={row['auc']:.4f}")

    df = pd.DataFrame(rows)
    # deg_clean'e göre ΔEER (bozulma kaybı)
    if "deg_clean" in df["set"].values:
        base = df.loc[df["set"] == "deg_clean", "eer_pct"].iloc[0]
        df["delta_eer"] = float("nan")
        m = df["set"].str.startswith("deg_")
        df.loc[m, "delta_eer"] = df.loc[m, "eer_pct"] - base
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        df.to_csv(a.out, index=False)
        print("Kaydedildi:", a.out)


if __name__ == "__main__":
    main()