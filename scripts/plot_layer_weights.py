"""SSL head checkpoint'lerinden öğrenilen katman ağırlıklarını (softmax) çizer.

Kullanım (CPU yeterli):
  python scripts/plot_layer_weights.py --ckpts checkpoints/wav2vec2_clean_seed1.pt checkpoints/wav2vec2_clean_seed2.pt --out figures/layer_weights_wav2vec2_clean.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def load_weights(path):
    # Checkpoint formatı: {"model": state_dict, "cfg", "epoch", "dev_eer"}
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    logits = sd["layer_logits"].float()
    # Softmax = modelin gerçekten kullandığı katman ağırlıkları
    return torch.softmax(logits, dim=0).numpy(), ck.get("dev_eer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Öğrenilen katman ağırlıkları")
    a = ap.parse_args()

    ws = [load_weights(p)[0] for p in a.ckpts]
    ws = np.stack(ws)                      # [seed, 13]
    mean, std = ws.mean(0), ws.std(0)
    x = np.arange(len(mean))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, mean, yerr=std, capsize=3, color="#3b6ea8")
    ax.axhline(1 / len(mean), ls="--", c="gray", lw=1, label="Eşit ağırlık (1/13)")
    ax.set_xticks(x)
    ax.set_xlabel("Transformer katmanı (0 = CNN çıkışı)")
    ax.set_ylabel("Softmax ağırlığı")
    ax.set_title(f"{a.title} (n={len(ws)} seed, ort ± std)")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print("En yüksek 3 katman:", np.argsort(mean)[::-1][:3].tolist())
    print("Kaydedildi:", a.out)


if __name__ == "__main__":
    main()