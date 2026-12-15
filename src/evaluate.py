"""
Değerlendirme pipeline'ı.  (Sahibi: K5)

Tek komut: bir checkpoint'i (CNN ya da SSL başlığı) alır, bütün test setlerinde çalıştırır,
sonuçları ortak formatta results/<exp_id>_seed<N>.csv dosyasına yazar.

Kullanım (Kaggle):
    # CNN: dev/eval/itw K1'in Log-Mel önbelleğinden, 8 bozulma koşulu K2'nin setinden (Log-Mel anlık)
    python -m src.evaluate --ckpt checkpoints/cnn_clean_seed1.pt \
        --feat-dir /kaggle/input/datasets/ftmyldz03/dfad-logmel/cache/logmel

    # SSL: hepsi embedding dataset'inden (deg_<koşul>_<model>.npy dosyaları dahil)
    python -m src.evaluate --ckpt checkpoints/hubert_aug_seed1.pt \
        --feat-dir /kaggle/input/datasets/ftmyldz03/ssl-embeddings-hubert/ssl

    # sadece bazı setler / hızlı deneme
    python -m src.evaluate --ckpt ... --feat-dir ... --sets dev eval --limit 500

Setler: dev (eşik için), eval, itw, deg (= 8 koşulun hepsi) ya da tek tek deg_mp3_16 gibi.
F1 eşiği dev setindeki EER noktasından alınır; dev verilmezse F1 boş kalır.

Çıktı (uzun format, her satır bir set × saldırı):
    exp_id, model, train_data, seed, set, condition, attack, n, n_bonafide, n_spoof,
    eer_pct, auc, f1_macro, delta_eer, threshold, ckpt, date
  - attack = "all" satırı setin tamamı; A07..A19 satırları saldırı bazında EER
    (tüm bonafide + o saldırının sahte sesleri). itw için sadece "all".
  - delta_eer yalnız deg_* setlerinde: EER(koşul) - EER(deg_clean), aynı saldırı için.
  - model: cnn | cnn_cmn | wav2vec2 | hubert | wavlm ; train_data: clean | aug

--scores-dir verilirse ses başına skorlar da yazılır (utt_id, label, attack, score):
In-the-Wild konuşmacı bazında analiz (K1) ve Grad-CAM örnek seçimi bunları kullanır.
Bu dosyalar büyük olabilir; repoya değil /kaggle/working altına yazın.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CachedFeatureDataset
from src.features.logmel import LogMel
from src.metrics import eer_and_threshold, per_attack, summarize

# K2'nin koşul sırası (raporda tablolar bu sırayla); telefon koşulu gsm ya da g711 olabilir
CONDITION_ORDER = ["clean", "mp3_16", "mp3_32", "opus_12", "gsm", "g711", "noise_20", "noise_10", "noise_5"]
COLUMNS = ["exp_id", "model", "train_data", "seed", "set", "condition", "attack", "n", "n_bonafide",
           "n_spoof", "eer_pct", "auc", "f1_macro", "delta_eer", "threshold", "ckpt", "date"]


# --------------------------------------------------------------------------- #
# Checkpoint ve deney bilgisi
# --------------------------------------------------------------------------- #
def load_checkpoint(path: str | Path, device="cpu"):
    from src.train import build_model  # K3'ün model seçimi (tek kaynak)

    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    # ağırlıklar checkpoint'ten gelecek: ImageNet ağırlığını boşuna indirmesin (Kaggle'da internet gerekmesin)
    build_cfg = {**cfg, "model": {**cfg["model"], "pretrained": False}}
    model = build_model(build_cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


def experiment_meta(cfg: dict) -> dict:
    """Config'ten sonuç CSV'sinin kimlik kolonları."""
    d = cfg.get("data", {})
    if cfg["model"]["name"] == "resnet18":
        # CMN'li CNN (K3, model.cmn: true) tablolarda ayrı satır olsun diye ayrı ad alır
        model, feat = ("cnn_cmn" if cfg["model"].get("cmn") else "cnn"), "logmel"
    else:
        model = feat = d.get("feature_name", cfg["model"]["name"])
    train_data = "aug" if "aug" in str(d.get("train_split", "")) else "clean"
    return {"exp_id": cfg.get("exp_id", f"{model}_{train_data}"), "model": model,
            "train_data": train_data, "seed": int(cfg.get("seed", 0)), "feature_name": feat}


def is_cnn(meta: dict) -> bool:
    """Log-Mel CNN mi (cnn, cnn_cmn)? SSL başlıkları embedding okur, CNN'ler Log-Mel."""
    return meta["feature_name"] == "logmel"


def condition_of(set_name: str) -> str:
    return set_name[4:] if set_name.startswith("deg_") else "clean"


def _cond_key(c: str) -> int:
    return CONDITION_ORDER.index(c) if c in CONDITION_ORDER else len(CONDITION_ORDER)


# --------------------------------------------------------------------------- #
# Set çözümleme
# --------------------------------------------------------------------------- #
def available_deg_sets(feat_dir: Path, feature_name: str, raw_ok: bool, deg_root=None) -> list[str]:
    """Önbellekteki deg_* setleri; yoksa (CNN) K2'nin indeksindeki koşullar."""
    cached = sorted(p.name[: -len(f"_{feature_name}.npy")]
                    for p in feat_dir.glob(f"deg_*_{feature_name}.npy"))
    if cached:
        names = cached
    elif raw_ok:
        from src.augment.index import load_degraded_index
        names = [f"deg_{c}" for c in load_degraded_index(root=deg_root)["condition"].unique()]
    else:
        names = []
    return sorted(names, key=lambda s: _cond_key(condition_of(s)))


def expand_sets(requested: list[str], deg_sets: list[str]) -> list[str]:
    out = []
    for s in requested:
        if s == "deg":
            if not deg_sets:
                print("UYARI: hiç bozuk set bulunamadı (deg atlandı)")
            out += deg_sets
        else:
            out.append(s)
    # dev her zaman önce (eşik için); tekrarları at
    out = sorted(dict.fromkeys(out), key=lambda s: 0 if s == "dev" else 1)
    return out


def make_dataset(set_name: str, feat_dir: Path, feature_name: str, raw_ok: bool, deg_root=None):
    """(dataset, ham_ses_mi). Önbellek varsa onu, yoksa (yalnız CNN, deg_*) ham sesi kullanır."""
    if (feat_dir / f"{set_name}_{feature_name}.npy").exists():
        return CachedFeatureDataset(feat_dir, split=set_name, name=feature_name), False
    if raw_ok and set_name.startswith("deg_"):
        from src.augment.index import degraded_dataset
        return degraded_dataset(condition_of(set_name), root=deg_root), True
    raise FileNotFoundError(f"{feat_dir / f'{set_name}_{feature_name}.npy'} yok "
                            f"(ham ses yolu yalnız CNN'in deg_* setleri için var)")


# --------------------------------------------------------------------------- #
# Skorlama
# --------------------------------------------------------------------------- #
@torch.no_grad()
def score_dataset(model, ds, device, featurizer=None, batch_size=256, num_workers=2) -> pd.DataFrame:
    """Ses başına skor tablosu: utt_id, label, attack, score (= logit[1] - logit[0])."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    utts, labels, attacks, scores = [], [], [], []
    for b in loader:
        if "feat" in b:
            x = b["feat"].to(device, non_blocking=True)
        else:
            x = featurizer(b["wave"].to(device, non_blocking=True))
        lg = model(x).float()
        scores.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
        labels.append(torch.as_tensor(b["label"]).numpy())
        attacks += list(b["attack"])
        utts += list(b["utt_id"])
    return pd.DataFrame({"utt_id": utts, "label": np.concatenate(labels).astype(int),
                         "attack": attacks, "score": np.concatenate(scores)})


def rows_for_set(set_name: str, sc: pd.DataFrame, threshold, meta: dict) -> list[dict]:
    y, s, a = sc["label"].values, sc["score"].values, sc["attack"].values
    base = {k: meta[k] for k in ("exp_id", "model", "train_data", "seed")}
    base.update(set=set_name, condition=condition_of(set_name),
                threshold=threshold if threshold is not None else float("nan"))
    rows = [{**base, "attack": "all", **summarize(y, s, threshold)}]
    spoof_attacks = set(a[y == 0])
    if len(spoof_attacks) > 1:  # ASVspoof setleri (itw'de tek "itw_spoof" var)
        rows += [{**base, "attack": k, **v} for k, v in per_attack(y, s, a, threshold).items()]
    return rows


def add_delta_eer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["delta_eer"] = np.nan
    ref = df[df["set"] == "deg_clean"].set_index("attack")["eer_pct"]
    if len(ref):
        m = df["set"].str.startswith("deg_")
        df.loc[m, "delta_eer"] = df.loc[m, "eer_pct"] - df.loc[m, "attack"].map(ref)
    return df


# --------------------------------------------------------------------------- #
def evaluate(ckpt, feat_dir, sets=("dev", "eval", "itw", "deg"), out_dir="results", deg_root=None,
             scores_dir=None, batch_size=256, num_workers=2, limit=None, device=None) -> pd.DataFrame:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    feat_dir = Path(feat_dir)
    model, cfg = load_checkpoint(ckpt, device)
    meta = experiment_meta(cfg)
    raw_ok = is_cnn(meta)                     # ham sesten Log-Mel yalnız CNN için anlamlı
    featurizer = LogMel().to(device) if raw_ok else None

    deg_sets = available_deg_sets(feat_dir, meta["feature_name"], raw_ok, deg_root) if "deg" in sets else []
    todo = expand_sets(list(sets), deg_sets)
    print(f"[{meta['exp_id']} seed={meta['seed']}] model={meta['model']} train={meta['train_data']} "
          f"setler: {' '.join(todo)}", flush=True)

    threshold, rows = None, []
    for name in todo:
        try:
            ds, raw = make_dataset(name, feat_dir, meta["feature_name"], raw_ok, deg_root)
        except FileNotFoundError as e:
            print(f"  UYARI: {name} atlandı -> {e}", flush=True)
            continue
        if limit:  # hata ayıklama: karışık küçük alt küme (iki sınıf da gelsin diye rastgele)
            idx = np.random.default_rng(0).permutation(len(ds))[:limit]
            ds = Subset(ds, idx)
        bs = min(batch_size, 64) if raw else batch_size
        sc = score_dataset(model, ds, device, featurizer, bs, num_workers)
        if scores_dir:
            p = Path(scores_dir) / f"{meta['exp_id']}_seed{meta['seed']}_{name}.csv"
            p.parent.mkdir(parents=True, exist_ok=True)
            sc.to_csv(p, index=False)
        if name == "dev":
            threshold = eer_and_threshold(sc["label"], sc["score"])[1]
        r = rows_for_set(name, sc, threshold, meta)
        rows += r
        print(f"  {name:12s} n={r[0]['n']:6d}  EER={r[0]['eer_pct']:6.2f}%  AUC={r[0]['auc']:.4f}  "
              f"F1={r[0]['f1_macro']:.4f}" + (f"  (eşik {threshold:.4f})" if name == "dev" else ""), flush=True)

    if threshold is None:
        print("UYARI: dev değerlendirilmedi, F1 boş (NaN). F1 için --sets'e dev ekleyin.", flush=True)
    if not rows:
        raise RuntimeError("Hiçbir set değerlendirilemedi; --feat-dir yolunu kontrol edin")
    df = add_delta_eer(pd.DataFrame(rows))
    df["ckpt"] = Path(ckpt).name
    df["date"] = dt.date.today().isoformat()
    df = df[COLUMNS]
    if out_dir:
        out = Path(out_dir) / f"{meta['exp_id']}_seed{meta['seed']}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, float_format="%.6g")
        print("Kaydedildi:", out, flush=True)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--feat-dir", required=True,
                    help="CNN: Log-Mel önbelleği, SSL: embedding klasörü (<set>_<ad>.npy + <set>_index.csv)")
    ap.add_argument("--sets", nargs="+", default=["dev", "eval", "itw", "deg"])
    ap.add_argument("--deg-root", default=None, help="K2'nin bozuk set kökü (Kaggle'da otomatik bulunur)")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--scores-dir", default=None, help="ses başına skorlar (örn. /kaggle/working/scores)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="hata ayıklama: set başına örnek sayısı")
    a = ap.parse_args(argv)
    evaluate(a.ckpt, a.feat_dir, a.sets, a.out_dir, a.deg_root, a.scores_dir,
             a.batch_size, a.num_workers, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
