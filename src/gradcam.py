"""
CNN (Log-Mel + ResNet18) için Grad-CAM analizi.  (Sahibi: K5)

Soru: Model hangi zaman-frekans bölgelerine bakarak karar veriyor, bozulma bu odağı kaydırıyor mu?

Yöntem (Selvaraju vd., 2017): son konvolüsyon bloğunun (net.layer4) aktivasyonları A_k ve
hedef sınıf logit'inin bunlara göre gradyanı alınır; kanal ağırlığı w_k = gradyanın uzamsal
ortalaması, CAM = ReLU(sum_k w_k A_k). CAM girişin boyutuna ([80, 401]) büyütülür ve her ses
için [0, 1] aralığına normalize edilir. (pytorch-grad-cam'deki GradCAM ile aynı hesap; bağımlılık
sorunları yaşamamak için burada hook'larla yazıldı.)

Hedef sınıf: sesin GERÇEK etiketi. Yalnız doğru sınıflandırılan sesler kullanılır.

Analizler:
  1) Ortalama CAM: gerçek ve sahte sesler için ayrı ayrı [80, 401] ortalama harita.
  2) Frekans profili: CAM zaman ekseninde ortalanır -> mel bandı başına önem [80].
  3) Bozulma karşılaştırması: aynı sesler (deg_clean ile deg_mp3_16, deg_gsm, ...) için profiller.
     MP3/GSM yüksek frekansları kestiği için, model yüksek bantlara bakıyorsa dayanıklılık kaybını
     bu açıklar.

Kullanım (Kaggle, GPU):
    python -m src.gradcam --ckpt checkpoints/cnn_clean_seed1.pt \
        --feat-dir /kaggle/input/.../logmel --conditions clean mp3_16 gsm noise_10 --n 2000

Çıktılar (--out-dir, varsayılan results/figures):
    gradcam_<exp>_mean.png        ortalama CAM (gerçek / sahte / fark)
    gradcam_<exp>_profile.png     frekans profili: gerçek vs sahte (eval seti)
    gradcam_<exp>_conditions.png  frekans profili: koşullar (aynı sesler)
    gradcam_<exp>_examples.png    birkaç örnek: Log-Mel + CAM
    gradcam_<exp>_profiles.csv    profillerin sayısal hali (tablo/yorum için)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.features.logmel import LOGMEL_CFG, LogMel

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COND_COLORS = {"clean": "#257de0", "mp3_16": "#f47230", "mp3_32": "#f2a600", "opus_12": "#ee7fac",
               "gsm": "#00b894", "g711": "#00b894", "noise_20": "#6a4ce2", "noise_10": "#6a4ce2",
               "noise_5": "#ec4647"}


# --------------------------------------------------------------------------- #
# Grad-CAM çekirdeği
# --------------------------------------------------------------------------- #
class GradCAM:
    """layer: "layer4" (son blok, frekans ekseninde 3 hücre: kaba) ya da "layer3" (5 hücre, daha ince)."""

    def __init__(self, model: torch.nn.Module, layer: "str | torch.nn.Module" = "layer4"):
        self.model = model.eval()
        self.layer = getattr(model.net, layer) if isinstance(layer, str) else layer
        self._act = self._grad = None
        self._h = [self.layer.register_forward_hook(self._fwd)]

    def _fwd(self, module, inp, out):
        self._act = out
        out.register_hook(self._bwd)

    def _bwd(self, grad):
        self._grad = grad

    def remove(self):
        for h in self._h:
            h.remove()

    def __call__(self, x: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, 80, T] Log-Mel, target: [B] sınıf (0 spoof, 1 bonafide).
        Döner: (cam [B, 80, T] 0..1, logits [B, 2])."""
        x = x.float().requires_grad_(False)
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x).float()
            sel = logits.gather(1, target.view(-1, 1)).sum()
            sel.backward()
        w = self._grad.mean(dim=(2, 3), keepdim=True)                # [B, C, 1, 1]
        cam = F.relu((w * self._act).sum(1, keepdim=True))           # [B, 1, h, w]
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        mx = cam.flatten(1).max(1).values.view(-1, 1, 1)
        cam = torch.where(mx > 0, cam / mx.clamp_min(1e-12), torch.zeros_like(cam))
        return cam.detach(), logits.detach()


def mel_center_hz(n_mels: int = LOGMEL_CFG["n_mels"], sr: int = LOGMEL_CFG["sample_rate"]) -> np.ndarray:
    """torchaudio MelSpectrogram (htk ölçeği, 0..sr/2) bantlarının merkez frekansları (Hz)."""
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10 ** (m / 2595.0) - 1.0)
    pts = np.linspace(hz2mel(0.0), hz2mel(sr / 2), n_mels + 2)
    return mel2hz(pts[1:-1])


# --------------------------------------------------------------------------- #
# Toplama
# --------------------------------------------------------------------------- #
def run_cams(model, ds, device, featurizer=None, batch_size=32, num_workers=2, keep_examples=4, layer="layer4"):
    """Bir veri setinde CAM'leri hesaplar; doğru sınıflananların ortalamasını tutar (bellekte biriktirmeden).

    Döner: dict(sum_cam={0:[80,T],1:[80,T]}, count={0:n,1:n}, profiles=DataFrame[utt_id,label,correct,p0..p79],
                examples=list[(feat, cam, label, utt_id)])
    """
    cam_fn = GradCAM(model, layer)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    sums, counts, prof_rows, examples = {}, {0: 0, 1: 0}, [], []
    try:
        for b in loader:
            x = b["feat"].to(device) if "feat" in b else featurizer(b["wave"].to(device))
            y = torch.as_tensor(b["label"]).to(device)
            cam, logits = cam_fn(x, y)
            correct = logits.argmax(1) == y
            prof = cam.mean(dim=2).cpu().numpy()                    # zaman ortalaması -> [B, 80]
            for i, u in enumerate(b["utt_id"]):
                prof_rows.append((u, int(y[i]), bool(correct[i]), prof[i]))
            for c in (0, 1):
                m = correct & (y == c)
                if m.any():
                    s = cam[m].sum(0).cpu().numpy()
                    sums[c] = sums.get(c, 0) + s
                    counts[c] += int(m.sum())
                    if sum(e[2] == c for e in examples) < keep_examples // 2:
                        j = int(torch.nonzero(m)[0])
                        examples.append((x[j].detach().cpu().numpy(), cam[j].cpu().numpy(), c, b["utt_id"][j]))
    finally:
        cam_fn.remove()
    P = np.stack([r[3] for r in prof_rows]) if prof_rows else np.zeros((0, 80))
    profiles = pd.DataFrame(P, columns=[f"p{i}" for i in range(P.shape[1])])
    profiles.insert(0, "correct", [r[2] for r in prof_rows])
    profiles.insert(0, "label", [r[1] for r in prof_rows])
    profiles.insert(0, "utt_id", [r[0] for r in prof_rows])
    return {"sum_cam": sums, "count": counts, "profiles": profiles, "examples": examples}


def _balanced_subset(ds, n: int, seed: int = 0):
    """İki sınıftan eşit sayıda (n/2) örnek; ds.labels gerekir."""
    labels = np.asarray(ds.labels)
    rng = np.random.default_rng(seed)
    idx = []
    for c in (1, 0):
        pool = np.flatnonzero(labels == c)
        idx += list(rng.choice(pool, size=min(len(pool), n // 2), replace=False))
    return Subset(ds, sorted(int(i) for i in idx))


# --------------------------------------------------------------------------- #
# Grafikler
# --------------------------------------------------------------------------- #
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, labelsize=8)


def _freq_axis(ax, hz):
    ticks = [250, 500, 1000, 2000, 4000, 8000]
    pos = [int(np.argmin(np.abs(hz - t))) for t in ticks]
    return pos, [f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks]


def plot_mean(res, out, title, lang="tr"):
    import matplotlib.pyplot as plt
    hz = mel_center_hz()
    names = {"tr": ("Gerçek (bonafide)", "Sahte (spoof)", "Fark: sahte − gerçek", "Zaman (sn)", "Frekans (Hz)"),
             "en": ("Bona fide", "Spoof", "Difference: spoof − bona fide", "Time (s)", "Frequency (Hz)")}[lang]
    m = {c: res["sum_cam"][c] / res["count"][c] for c in (0, 1) if res["count"][c] > 0}
    if len(m) < 2:
        return False
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    T = m[1].shape[1]
    ext = [0, T * LOGMEL_CFG["hop_length"] / LOGMEL_CFG["sample_rate"], 0, m[1].shape[0]]
    for ax, (arr, t, cmap, vmin, vmax) in zip(axes, [
            (m[1], f"{names[0]} (n={res['count'][1]})", "viridis", 0, None),
            (m[0], f"{names[1]} (n={res['count'][0]})", "viridis", 0, None),
            (m[0] - m[1], names[2], "RdBu_r", None, None)]):
        if cmap == "RdBu_r":
            v = np.abs(arr).max()
            vmin, vmax = -v, v
        im = ax.imshow(arr, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, extent=ext)
        ax.set_title(t, fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel(names[3], fontsize=8, color=TEXT2)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
        _style(ax)
    pos, lab = _freq_axis(axes[0], hz)
    axes[0].set_yticks(pos, lab)
    axes[0].set_ylabel(names[4], fontsize=8, color=TEXT2)
    fig.suptitle(title, fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return True


def plot_profiles(curves: dict, out, title, lang="tr", colors=None):
    """curves: {etiket: (profil[80], renk)}; x = frekans (log ölçek), y = ortalama CAM."""
    import matplotlib.pyplot as plt
    hz = mel_center_hz()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for name, (p, col, ls) in curves.items():
        ax.plot(hz, p, color=col, lw=2, ls=ls, label=name)
    ax.set_xscale("log")
    ax.set_xlim(hz[0], hz[-1])
    ax.set_xticks([250, 500, 1000, 2000, 4000, 8000], ["250", "500", "1k", "2k", "4k", "8k"])
    ax.set_xlabel("Frekans (Hz)" if lang == "tr" else "Frequency (Hz)", fontsize=9, color=TEXT2)
    ax.set_ylabel("Ortalama Grad-CAM" if lang == "tr" else "Mean Grad-CAM", fontsize=9, color=TEXT2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    ax.axvline(3400, color=TEXT2, lw=0.8, ls=":")  # telefon bandının üst sınırı (GSM/G.711)
    ax.text(3400, 0.02, " 3.4k", transform=ax.get_xaxis_transform(), fontsize=7, color=TEXT2)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def plot_examples(examples, out, lang="tr"):
    import matplotlib.pyplot as plt
    if not examples:
        return
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 4.2), squeeze=False)
    lab = {1: "gerçek" if lang == "tr" else "bona fide", 0: "sahte" if lang == "tr" else "spoof"}
    for j, (feat, cam, c, u) in enumerate(examples):
        axes[0][j].imshow(feat, origin="lower", aspect="auto", cmap="magma")
        axes[0][j].set_title(f"{u} ({lab[c]})", fontsize=8, color=TEXT, loc="left")
        axes[1][j].imshow(feat, origin="lower", aspect="auto", cmap="gray")
        axes[1][j].imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.45)
        for a in (axes[0][j], axes[1][j]):
            a.set_xticks([]); a.set_yticks([])
    axes[0][0].set_ylabel("Log-Mel", fontsize=8)
    axes[1][0].set_ylabel("Grad-CAM", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def analyze(ckpt, feat_dir=None, conditions=("clean", "mp3_16", "gsm", "noise_10"), n=2000,
            out_dir="results/figures", deg_root=None, eval_set="eval", batch_size=32, num_workers=2,
            lang="tr", device=None, layer="layer4", all_samples=False):
    """all_samples=True: yanlış sınıflanan sesler de profile girer (ITW gibi modelin çoğunu yanlış
    bildiği setlerde 'model neye bakıyor' sorusu için; ortalama CAM haritası yine yalnız doğrulardan)."""
    from src.evaluate import condition_of, experiment_meta, is_cnn, load_checkpoint, make_dataset

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = load_checkpoint(ckpt, device)
    meta = experiment_meta(cfg)
    if not is_cnn(meta):
        raise ValueError("Grad-CAM yalnız CNN (resnet18) checkpoint'leri için")
    featurizer = LogMel().to(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (f"{meta['exp_id']}_seed{meta['seed']}" + ("" if layer == "layer4" else f"_{layer}")
           + ("" if eval_set == "eval" else f"_{eval_set}"))
    rows = []
    hz = mel_center_hz()

    # 1-2) eval setinde gerçek vs sahte
    if feat_dir is not None:
        ds, _ = make_dataset(eval_set, Path(feat_dir), "logmel", True, deg_root)
        res = run_cams(model, _balanced_subset(ds, n), device, featurizer, batch_size, num_workers, layer=layer)
        print(f"[{tag}] {eval_set}: doğru sınıflanan gerçek={res['count'][1]} sahte={res['count'][0]}", flush=True)
        plot_mean(res, out_dir / f"gradcam_{tag}_mean.png", f"Grad-CAM — {tag} ({eval_set})", lang)
        pr = res["profiles"] if all_samples else res["profiles"][res["profiles"]["correct"]]
        pc = [c for c in pr.columns if c.startswith("p")]
        prof = {c: pr[pr["label"] == c][pc].mean().values for c in (1, 0)}
        names = ("Gerçek", "Sahte") if lang == "tr" else ("Bona fide", "Spoof")
        plot_profiles({names[0]: (prof[1], "#257de0", "-"), names[1]: (prof[0], "#f47230", "-")},
                      out_dir / f"gradcam_{tag}_profile.png",
                      ("Frekans profili — " if lang == "tr" else "Frequency profile — ") + tag, lang)
        plot_examples(res["examples"], out_dir / f"gradcam_{tag}_examples.png", lang)
        for c in (1, 0):
            rows.append({"set": eval_set, "class": "bonafide" if c else "spoof",
                         "n": int((pr["label"] == c).sum()), "samples": "all" if all_samples else "correct",
                         **{f"{h:.0f}Hz": v for h, v in zip(hz, prof[c])}})

    # 3) aynı seslerde koşul karşılaştırması (K2'nin bozuk setleri utt_id'leri ortak)
    curves, common = {}, None
    if conditions:
        dss = {}
        for c in conditions:
            try:
                dss[c], _ = make_dataset(f"deg_{c}", Path(feat_dir or "."), "logmel", True, deg_root)
            except FileNotFoundError as e:
                print(f"  UYARI: {c} atlandı -> {e}")
        if "clean" in dss:
            base = _balanced_subset(dss["clean"], n)
            keep_utts = [dss["clean"]._utts[i] for i in base.indices]
            for c, ds in dss.items():
                pos = {u: i for i, u in enumerate(ds._utts)}
                sub = Subset(ds, [pos[u] for u in keep_utts if u in pos])
                res = run_cams(model, sub, device, featurizer, batch_size, num_workers, keep_examples=0, layer=layer)
                p = res["profiles"]
                # karşılaştırma adil olsun: temizde doğru sınıflanan sesler, tüm koşullarda aynı küme
                if common is None:
                    common = set(p.loc[p["correct"], "utt_id"])
                p = p[p["utt_id"].isin(common)]
                pc = [k for k in p.columns if k.startswith("p")]
                prof = p[pc].mean().values
                curves[c] = prof
                rows.append({"set": f"deg_{c}", "class": "all", "n": len(p), "samples": "correct",
                             **{f"{h:.0f}Hz": v for h, v in zip(hz, prof)}})
                print(f"  deg_{c}: {len(p)} ses", flush=True)
    if curves:
        lbl = _cond_labels(lang)
        plot_profiles({lbl.get(c, c): (v, COND_COLORS.get(c, TEXT2), "-" if c == "clean" else "--")
                       for c, v in curves.items()},
                      out_dir / f"gradcam_{tag}_conditions.png",
                      ("Bozulmanın odağa etkisi — " if lang == "tr" else "Effect of degradation — ") + tag, lang)
    if rows:
        df = pd.DataFrame(rows)
        df.insert(0, "layer", layer)
        df.insert(0, "seed", meta["seed"])
        df.insert(0, "train_data", meta["train_data"])
        df.insert(0, "model", meta["model"])
        df.to_csv(out_dir / f"gradcam_{tag}_profiles.csv", index=False, float_format="%.5f")
    print("Yazıldı:", out_dir, flush=True)
    return rows


def _cond_labels(lang):
    tr = {"clean": "Temiz", "mp3_16": "MP3 16k", "mp3_32": "MP3 32k", "opus_12": "Opus 12k", "gsm": "GSM",
          "g711": "G.711", "noise_20": "Gürültü 20dB", "noise_10": "Gürültü 10dB", "noise_5": "Gürültü 5dB"}
    en = {**tr, "clean": "Clean", "noise_20": "Noise 20dB", "noise_10": "Noise 10dB", "noise_5": "Noise 5dB"}
    return tr if lang == "tr" else en


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CNN Grad-CAM analizi")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--feat-dir", default=None, help="Log-Mel önbelleği (eval seti için)")
    ap.add_argument("--conditions", nargs="*", default=["clean", "mp3_16", "gsm", "noise_10"])
    ap.add_argument("--n", type=int, default=2000, help="set başına ses (yarısı gerçek, yarısı sahte)")
    ap.add_argument("--deg-root", default=None)
    ap.add_argument("--out-dir", default="results/figures")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--lang", choices=["tr", "en"], default="tr")
    ap.add_argument("--eval-set", default="eval", help="gerçek/sahte karşılaştırmasının seti: eval ya da itw")
    ap.add_argument("--all-samples", action="store_true",
                    help="frekans profiline yanlış sınıflananları da kat (ITW için önerilir)")
    ap.add_argument("--layer", choices=["layer4", "layer3"], default="layer4",
                    help="layer4: plandaki son konvolüsyon katmanı; layer3: frekans çözünürlüğü 2 kat")
    a = ap.parse_args(argv)
    analyze(a.ckpt, a.feat_dir, a.conditions, a.n, a.out_dir, a.deg_root, batch_size=a.batch_size,
            num_workers=a.num_workers, lang=a.lang, layer=a.layer, eval_set=a.eval_set,
            all_samples=a.all_samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
