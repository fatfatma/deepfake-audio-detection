"""
Ortak eğitim döngüsü.  (Sahibi: K3; K4 kendi modelini build_model'a ekleyerek aynı döngüyü kullanır)

Kullanım:
    python -m src.train --config configs/cnn.yaml
    python -m src.train --config configs/cnn.yaml --seed 2          # ikinci seed
    python -m src.train --config configs/cnn.yaml --subset 1000     # hızlı hata ayıklama

Veri sözleşmesi:
    Dataset her örnek için {"feat" | "wave", "label", "attack", "utt_id"} döndürür.
    - "feat" varsa doğrudan modele verilir (önbellekli Log-Mel ya da K4'ün embedding'i).
    - "wave" varsa GPU'da Log-Mel'e çevrilip modele verilir.
    Modelin çıktısı [B, 2] logit'tir. Sıra: 0 = spoof, 1 = bonafide. Skor = logit[1] - logit[0].

Her epoch sonunda dev EER hesaplanır, en iyi checkpoint kaydedilir, dev EER
`early_stop_patience` epoch boyunca düzelmezse eğitim durur.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader, Subset

from src.data.dataset import AudioDataset, CachedFeatureDataset
from src.features.logmel import LogMel
from src.utils.seed import set_seed


# --------------------------------------------------------------------------- #
# Model seçimi: K4 buraya kendi modelini ekler
# --------------------------------------------------------------------------- #
def build_model(cfg: dict) -> nn.Module:
    name = cfg["model"]["name"]
    if name == "resnet18":
        from src.models.resnet import build_resnet18
        return build_resnet18(pretrained=cfg["model"].get("pretrained", True),
                              cmn=cfg["model"].get("cmn", False),
                              norm=cfg["model"].get("norm"))
    if name == "ssl_head":
        from src.models.ssl_head import build_ssl_head  # K4
        return build_ssl_head(**cfg["model"].get("args", {}))
    raise ValueError(f"Bilinmeyen model: {name}")


# --------------------------------------------------------------------------- #
# Metrik. K5'in src/metrics.py dosyası gelince oradaki fonksiyon kullanılır.
# --------------------------------------------------------------------------- #
def compute_eer(labels, scores) -> float:
    try:
        from src.metrics import compute_eer as k5_eer  # K5
        return float(k5_eer(labels, scores))
    except ImportError:
        pass
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2.0)


# --------------------------------------------------------------------------- #
# Veri
# --------------------------------------------------------------------------- #
def make_dataset(cfg: dict, split: str, train: bool):
    d = cfg["data"]
    # train_cache_dir verilirse eğitim verisi oradan, dev/eval cache_dir'den okunur
    # (augmented eğitim: train_aug ayrı bir klasörde, dev temiz kalır). Yoksa davranış eskisi gibi.
    cache_dir = (d.get("train_cache_dir") if train else None) or d.get("cache_dir")
    if cache_dir:
        return CachedFeatureDataset(cache_dir, split=split, name=d.get("feature_name", "logmel"))
    return AudioDataset(d["index"], splits=split, train=train,
                        max_len=d.get("max_len", 64000), sample_rate=d.get("sample_rate", 16000))


def to_input(batch: dict, device, featurizer):
    if "feat" in batch:
        return batch["feat"].to(device, non_blocking=True)
    return featurizer(batch["wave"].to(device, non_blocking=True))


@torch.no_grad()
def predict(model, loader, device, featurizer):
    model.eval()
    labels, scores = [], []
    for batch in loader:
        x = to_input(batch, device, featurizer)
        logits = model(x).float()
        scores.append((logits[:, 1] - logits[:, 0]).cpu())
        labels.append(torch.as_tensor(batch["label"]))
    return torch.cat(labels).numpy(), torch.cat(scores).numpy()


# --------------------------------------------------------------------------- #
# Eğitim
# --------------------------------------------------------------------------- #
def train(cfg: dict, subset: int | None = None) -> dict:
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = cfg["train"]

    train_ds = make_dataset(cfg, cfg["data"]["train_split"], train=True)
    dev_ds = make_dataset(cfg, cfg["data"]["dev_split"], train=False)
    class_w = train_ds.class_weights()
    sampler = train_ds.balanced_sampler(seed=cfg["seed"]) if cfg["data"].get("balanced_sampler") else None

    if subset:  # hata ayıklama: küçük, karışık bir alt küme
        rng = np.random.default_rng(cfg["seed"])
        tr_idx = rng.permutation(len(train_ds))[:subset]
        dv_idx = rng.permutation(len(dev_ds))[: max(subset // 2, 200)]
        train_ds, dev_ds, sampler = Subset(train_ds, tr_idx), Subset(dev_ds, dv_idx), None

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=sampler is None,
                              sampler=sampler, num_workers=t["num_workers"], pin_memory=pin, drop_last=True)
    dev_loader = DataLoader(dev_ds, batch_size=t["batch_size"] * 2, shuffle=False,
                            num_workers=t["num_workers"], pin_memory=pin)

    model = build_model(cfg).to(device)
    featurizer = LogMel().to(device)  # sadece "wave" gelirse kullanılır

    # Sınıf dengesizliği: ya ağırlıklı loss ya dengeli sampler (ikisi birden olmaz)
    loss_fn = nn.CrossEntropyLoss(weight=None if sampler is not None else class_w.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"]) if t["scheduler"] == "cosine" else None
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    ckpt_dir = Path(cfg["output"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{cfg['exp_id']}_seed{cfg['seed']}.pt"

    best_eer, best_epoch, bad = float("inf"), -1, 0
    history = []
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for batch in train_loader:
            x = to_input(batch, device, featurizer)
            y = torch.as_tensor(batch["label"]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
            n += len(y)
        if sched is not None:
            sched.step()

        labels, scores = predict(model, dev_loader, device, featurizer)
        dev_eer = compute_eer(labels, scores)
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "dev_eer": dev_eer})
        print(f"[{cfg['exp_id']} seed={cfg['seed']}] epoch {epoch:02d}  "
              f"loss {total / max(n, 1):.4f}  dev EER {dev_eer * 100:.2f}%  ({time.time() - t0:.0f} sn)", flush=True)

        if dev_eer < best_eer:
            best_eer, best_epoch, bad = dev_eer, epoch, 0
            torch.save({"model": copy.deepcopy(model.state_dict()), "cfg": cfg,
                        "epoch": epoch, "dev_eer": dev_eer}, ckpt_path)
        else:
            bad += 1
            if bad >= t["early_stop_patience"]:
                print(f"Erken durdurma: {bad} epoch boyunca dev EER düzelmedi.", flush=True)
                break

    print(f"En iyi dev EER {best_eer * 100:.2f}% (epoch {best_epoch}) -> {ckpt_path}", flush=True)
    return {"best_dev_eer": best_eer, "best_epoch": best_epoch, "checkpoint": str(ckpt_path), "history": history}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="config'teki seed'i geçersiz kılar")
    ap.add_argument("--subset", type=int, default=None, help="hata ayıklama için kullanılacak örnek sayısı")
    args = ap.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = args.seed
    train(cfg, subset=args.subset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
