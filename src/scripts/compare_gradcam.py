"""
Temiz CNN ile CMN'li CNN'i karşılaştırır: ASVspoof'ta öğrenilen ipucu ITW'de ters mi çalışıyor?  (K5)

Hipotez (K3): ASVspoof'ta sahte seslerin gürültü tabanı / üst bant enerjisi gerçeklerden yüksek,
In-the-Wild'da tersi. Temiz CNN bu bant enerjisi farkını öğrenirse ITW'de ters karar verir.
CMN her Mel bandından sesin kendi zaman ortalamasını çıkardığı için tam bu ipucunu siler.

Panel A — Bant enerjisi farkı: ortalama Log-Mel(sahte) − ortalama Log-Mel(gerçek), dB, eval ve itw.
          Hipotez doğruysa üst bantlarda eval'de pozitif, itw'de negatif (ya da çok daha küçük).
Panel B — Grad-CAM frekans profili (sınıflar ortalaması): cnn vs cnn_cmn, eval (düz) ve itw (kesikli).

Kullanım:
    python scripts/compare_gradcam.py --logmel-dir <dfad-logmel/.../logmel> \
        --profiles results/figures_gradcam/*_profiles.csv --out results/figures_gradcam/gradcam_compare
Çıktı: <out>.png, <out>_band_energy.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gradcam import mel_center_hz  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLORS = {"cnn": "#257de0", "cnn_cmn": "#ee7fac"}
LABELS = {
    "tr": {"cnn": "CNN", "cnn_cmn": "CNN + CMN", "eval": "ASVspoof eval", "itw": "In-the-Wild",
           "freq": "Frekans (Hz)", "energy": "Sahte − gerçek (dB)", "cam": "Ortalama Grad-CAM",
           "a": "A) Bant enerjisi farkı", "b": "B) Modelin baktığı bantlar"},
    "en": {"cnn": "CNN", "cnn_cmn": "CNN + CMN", "eval": "ASVspoof eval", "itw": "In-the-Wild",
           "freq": "Frequency (Hz)", "energy": "Spoof − bona fide (dB)", "cam": "Mean Grad-CAM",
           "a": "A) Band energy difference", "b": "B) Bands the model attends to"},
}


def band_energy(logmel_dir: Path, split: str, n: int = 2000, seed: int = 0) -> dict:
    """Dengeli n sesin ortalama Log-Mel'i (zaman ve ses ortalaması), sınıf başına [80] (doğal log)."""
    x = np.load(logmel_dir / f"{split}_logmel.npy", mmap_mode="r")
    lab = pd.read_csv(logmel_dir / f"{split}_index.csv")["label"].values
    rng = np.random.default_rng(seed)
    out = {}
    for c in (1, 0):
        idx = np.sort(rng.choice(np.flatnonzero(lab == c), size=min(n // 2, int((lab == c).sum())), replace=False))
        acc = np.zeros(x.shape[1])
        for i in range(0, len(idx), 256):
            acc += np.asarray(x[idx[i:i + 256]], dtype=np.float32).mean(axis=2).sum(axis=0)
        out[c] = acc / len(idx)
    return out


def load_profiles(paths) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty or "model" not in df.columns:
        return pd.DataFrame()
    return df[df["set"].isin(["eval", "itw"]) & df["class"].isin(["bonafide", "spoof"])]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CNN vs CNN+CMN: bant enerjisi ve Grad-CAM karşılaştırması")
    ap.add_argument("--logmel-dir", default=None)
    ap.add_argument("--profiles", nargs="*", default=[])
    ap.add_argument("--layer", default="layer3", help="hangi katmanın profilleri çizilsin")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", default="results/figures_gradcam/gradcam_compare")
    ap.add_argument("--lang", choices=["tr", "en"], default="tr")
    a = ap.parse_args(argv)
    import matplotlib.pyplot as plt

    L = LABELS[a.lang]
    hz = mel_center_hz()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    to_db = 10.0 / np.log(10.0)          # doğal log güç farkı -> dB

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    # A) bant enerjisi
    ax = axes[0]
    rows = []
    if a.logmel_dir:
        for split, ls in (("eval", "-"), ("itw", "--")):
            try:
                e = band_energy(Path(a.logmel_dir), split, a.n)
            except FileNotFoundError as err:
                print("UYARI:", err)
                continue
            diff = (e[0] - e[1]) * to_db
            ax.plot(hz, diff, color=TEXT, ls=ls, lw=2, label=L[split])
            rows += [{"set": split, "hz": h, "bonafide": b, "spoof": s_, "spoof_minus_bonafide_db": d}
                     for h, b, s_, d in zip(hz, e[1], e[0], diff)]
            hi = hz > 4000
            print(f"{split}: üst bant (>4 kHz) sahte−gerçek = {diff[hi].mean():+.2f} dB, "
                  f"alt bant (<1 kHz) = {diff[hz < 1000].mean():+.2f} dB")
        ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_ylabel(L["energy"], fontsize=9, color=TEXT2)
    ax.set_title(L["a"], fontsize=10, color=TEXT, loc="left")

    # B) Grad-CAM profilleri
    ax = axes[1]
    prof = load_profiles(a.profiles)
    if not prof.empty:
        prof = prof[prof["layer"] == a.layer] if "layer" in prof.columns else prof
        cols = [c for c in prof.columns if c.endswith("Hz")]
        for (m, s), g in prof.groupby(["model", "set"]):
            if m not in MODEL_COLORS:
                continue
            g = g[g["train_data"] == "clean"] if (g["train_data"] == "clean").any() else g
            v = g[cols].mean().values      # sınıfların ortalaması
            ax.plot(hz, v, color=MODEL_COLORS[m], ls="-" if s == "eval" else "--", lw=2,
                    label=f"{L.get(m, m)} — {L[s]}")
        ax.set_ylim(bottom=0)
    ax.set_ylabel(L["cam"], fontsize=9, color=TEXT2)
    ax.set_title(L["b"], fontsize=10, color=TEXT, loc="left")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(hz[0], hz[-1])
        ax.set_xticks([250, 500, 1000, 2000, 4000, 8000], ["250", "500", "1k", "2k", "4k", "8k"])
        ax.set_xlabel(L["freq"], fontsize=9, color=TEXT2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelcolor=TEXT, labelsize=8)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=200, facecolor="white")
    plt.close(fig)
    if rows:
        pd.DataFrame(rows).to_csv(str(out) + "_band_energy.csv", index=False, float_format="%.5f")
    print("Yazıldı:", out.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
