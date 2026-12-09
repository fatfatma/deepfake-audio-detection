"""
Bozuk test setinin otomatik doğrulaması + görsel özet.  (Sahibi: K2)

    python scripts/validate_degraded.py --root /kaggle/input/asvspoof2019-la-degraded-eval-10k \
        --n-probe 200 --fig results/degraded_spectrograms.png

Kontroller:
  1. indeks: koşul başına kayıt sayısı eşit mi, relpath dosyaları gerçekten var mı
  2. noise_X: clean'e göre gerçekleşen SNR hedefe yakın mı (kazanç telafili; ölçekleme SNR'ı bozmasın)
  3. codec koşulları: clean'den gerçekten farklı mı, sessiz/NaN çıktı var mı
  3b. mp3: temiz sese göre kayma (lag) ~0 mı (gecikme düzeltmesi çalışıyor mu)
  4. gsm/g711: 4 kHz üstü enerji neredeyse yok mu (8 kHz örnekleme)
  5. tepe değeri 0.99'u aşan (kırpılmaya yakın) dosya oranı
  6. figür: 1 gerçek + 1 sahte ses için 8 koşulun spektrogramı (rapora girebilir)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import soundfile as sf

TARGET_SNR = {"noise_20": 20.0, "noise_10": 10.0, "noise_5": 5.0}


def _read(p):
    x, sr = sf.read(str(p), dtype="float32")
    assert sr == 16000, f"{p}: sr={sr}"
    return x


def gain_compensated_snr(clean, y):
    g = float(np.dot(clean, y) / (np.dot(clean, clean) + 1e-12))
    resid = y - g * clean
    return 10 * np.log10(np.mean((g * clean) ** 2) / (np.mean(resid**2) + 1e-12))


def lag_vs_clean(clean, y, max_lag=2000):
    """y'nin clean'e göre gecikmesi (örnek). Yalnızca dalga biçimini koruyan koşullarda (mp3) anlamlı."""
    from scipy.signal import correlate
    c = correlate(np.pad(y, (max_lag, max_lag)), clean, mode="valid", method="fft")
    return int(np.argmax(c)) - max_lag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="degraded_index.csv'nin bulunduğu klasör")
    ap.add_argument("--n-probe", type=int, default=200)
    ap.add_argument("--fig", default=None, help="spektrogram PNG yolu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    df = pd.read_csv(root / "degraded_index.csv", dtype={"utt_id": str})
    ok = True

    print("=== 1) İndeks ===")
    per = df.groupby("condition").size()
    print(per.to_string())
    if per.nunique() != 1:
        print("HATA: koşullar arasında kayıt sayısı eşit değil"); ok = False
    exists = df["relpath"].map(lambda r: (root / r).exists())
    print(f"var olan dosya: {exists.sum():,}/{len(df):,}")
    ok &= bool(exists.all())
    print("etiket dağılımı (clean):", df[df.condition == "clean"]["label"].value_counts().to_dict())

    rng = np.random.default_rng(args.seed)
    ids = rng.choice(df["utt_id"].unique(), size=min(args.n_probe, df["utt_id"].nunique()), replace=False)
    clean_paths = df[df.condition == "clean"].set_index("utt_id")["relpath"]
    rows = []
    peaks = {c: [] for c in per.index}
    for u in ids:
        clean = _read(root / clean_paths[u])
        for c, sub in df[df.utt_id == u].groupby("condition"):
            y = _read(root / sub["relpath"].iloc[0])
            peaks[c].append(float(np.abs(y).max()))
            rows.append(dict(
                utt=u, cond=c, n=len(y),
                finite=bool(np.isfinite(y).all()),
                silent=bool(np.abs(y).max() < 1e-3),
                diff=float(np.mean(np.abs(y - clean))),
                snr=gain_compensated_snr(clean, y) if c in TARGET_SNR else np.nan,
                lag=lag_vs_clean(clean, y) if c.startswith("mp3") else np.nan,
                hf=float((np.abs(np.fft.rfft(y)) ** 2)[np.fft.rfftfreq(len(y), 1 / 16000) > 4200].sum()
                         / ((np.abs(np.fft.rfft(y)) ** 2).sum() + 1e-12)),
            ))
    r = pd.DataFrame(rows)

    print(f"\n=== 2-5) {len(ids)} rastgele ses üzerinde koşul özeti ===")
    summ = r.groupby("cond").agg(n_ok=("n", lambda s: int((s == 64000).sum())), nan_or_inf=("finite", lambda s: int((~s).sum())),
                                 silent=("silent", "sum"), mean_abs_diff=("diff", "mean"),
                                 snr_mean=("snr", "mean"), snr_std=("snr", "std"), hf_ratio=("hf", "mean"),
                                 lag_med=("lag", "median"))
    summ["clip_risk_%"] = pd.Series({c: 100 * np.mean(np.array(v) > 0.99) for c, v in peaks.items()})
    print(summ.round(4).to_string())

    for c, tgt in TARGET_SNR.items():
        if c in summ.index and abs(summ.loc[c, "snr_mean"] - tgt) > 0.5:
            print(f"HATA: {c} ortalama SNR {summ.loc[c, 'snr_mean']:.2f} dB, hedef {tgt}"); ok = False
    for c in summ.index:
        if summ.loc[c, "n_ok"] != len(ids) or summ.loc[c, "nan_or_inf"] or summ.loc[c, "silent"]:
            print(f"HATA: {c}: uzunluk/NaN/sessizlik sorunu"); ok = False
        if c != "clean" and summ.loc[c, "mean_abs_diff"] < 1e-4:
            print(f"HATA: {c} temiz sesten farksız"); ok = False
    for c in [c for c in summ.index if c.startswith("mp3")]:
        if abs(summ.loc[c, "lag_med"]) > 10:                      # 1105 ise MP3 gecikmesi düzeltilmemiş demektir
            print(f"HATA: {c} temiz sese göre {summ.loc[c, 'lag_med']:.0f} örnek kaymış (baştaki sessizlik shortcut riski)"); ok = False
    for c in ("gsm", "g711"):
        if c in summ.index and summ.loc[c, "hf_ratio"] > 0.01:
            print(f"UYARI: {c} 4 kHz üstü enerji oranı yüksek: {summ.loc[c, 'hf_ratio']:.4f}")

    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        conds = list(per.index)
        order = ["clean", "mp3_32", "mp3_16", "opus_12", "gsm", "g711", "noise_20", "noise_10", "noise_5"]
        conds = [c for c in order if c in conds]
        clean_df = df[df.condition == "clean"]
        picks = [clean_df[clean_df.label == 1]["utt_id"].iloc[0], clean_df[clean_df.label == 0]["utt_id"].iloc[0]]
        fig, axes = plt.subplots(2, len(conds), figsize=(2.6 * len(conds), 5.2), squeeze=False)
        for i, u in enumerate(picks):
            for j, c in enumerate(conds):
                y = _read(root / df[(df.utt_id == u) & (df.condition == c)]["relpath"].iloc[0])
                axes[i][j].specgram(y, NFFT=512, Fs=16000, noverlap=352, cmap="magma", vmin=-120, vmax=-30)
                axes[i][j].set_title(f"{c}\n{'bonafide' if i == 0 else 'spoof'}", fontsize=8)
                axes[i][j].set_xticks([]); axes[i][j].set_yticks([])
        Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(); fig.savefig(args.fig, dpi=130)
        print(f"\nfigür -> {args.fig}")

    print("\nSONUÇ:", "TAMAM" if ok else "SORUN VAR (yukarıdaki HATA satırlarına bakın)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
