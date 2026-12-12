"""
Dondurulmuş SSL modelinden (Wav2Vec 2.0 / HuBERT / WavLM) embedding çıkarır.  (Sahibi: K4)

Her ses için 13 katmanın gizli durumu zaman ekseninde ortalanır -> [13, 768], fp16.

Kullanım (Kaggle, GPU T4):
    # önce hız testi: ilk 1000 ses (çıktı <out-dir>/_debug altına gider)
    python scripts/extract_embeddings.py --model wav2vec2 --set train --limit 1000 --out-dir /kaggle/working/ssl

    # gerçek çıkarım: birden fazla set arka arkaya
    python scripts/extract_embeddings.py --model wav2vec2 --set train dev eval --out-dir /kaggle/working/ssl

    # K2'nin setleri: train_aug ve deg_<koşul> (deg_clean, deg_mp3_16, deg_mp3_32, deg_opus_12, deg_gsm,
    # deg_noise_20, deg_noise_10, deg_noise_5); In-the-Wild: itw
    python scripts/extract_embeddings.py --model hubert --set train_aug itw deg_clean deg_gsm --out-dir /kaggle/working/ssl

Oturum kesilirse aynı komutu tekrar çalıştırın: kaldığı yerden devam eder (--no-resume ile sıfırdan).

Çıktılar (<out-dir>):
    <set>_<model>.npy            float16 memmap, şekil [N, 13, 768]
    <set>_index.csv              satır sırası .npy ile birebir aynı (utt_id, label, attack)
    <set>_<model>.progress.json  kaç satırın bittiği (devam etmek için)
Okumak için (K1'in sınıfı, adı verilmesi yeterli):
    CachedFeatureDataset("<out-dir>", split="train", name="wav2vec2")
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# repo kökünü import yoluna ekle (python scripts/... ile çalışınca src bulunsun)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# HuggingFace model adları
MODELS = {
    "wav2vec2": "facebook/wav2vec2-base",
    "hubert": "facebook/hubert-base-ls960",
    "wavlm": "microsoft/wavlm-base",
}
# HuggingFace preprocessor_config.json do_normalize degerleri: wav2vec2 ve hubert True, wavlm False (12.12.2026 dogrulandi)
NORMALIZE = {"wav2vec2": True, "hubert": True, "wavlm": False}
N_LAYERS, DIM = 13, 768
PLAIN_SPLITS = ("train", "dev", "eval", "itw")


# --------------------------------------------------------------------------- #
# torch gerektirmeyen yardımcılar (tests/test_ssl.py bunları test eder)
# --------------------------------------------------------------------------- #
def limit_dataset(ds, n: int):
    # K1'in cache_features.py'sindeki gibi: dataset'in ilk n kaydını bırak
    ds.df = ds.df.iloc[:n].reset_index(drop=True)
    # dataset'in kendi iç listelerini de kısalt
    ds._paths, ds._labels = ds._paths[:n], ds._labels[:n]
    ds._attacks, ds._utts = ds._attacks[:n], ds._utts[:n]
    return ds


def index_frame(ds) -> pd.DataFrame:
    # satır sırası = embedding sırası; K1'in CachedFeatureDataset'inin beklediği kolonlar
    df = pd.DataFrame({"utt_id": ds._utts, "label": ds._labels, "attack": ds._attacks})
    # bozuk setlerde koşul kolonu da varsa koru
    if "condition" in ds.df.columns:
        df["condition"] = ds.df["condition"].astype(str).tolist()
    return df


def write_or_check_index(index_csv: Path, df: pd.DataFrame, resume: bool) -> bool:
    """İndeks yoksa yazar. Varsa aynı sıradaysa True döner (devam edilebilir), farklıysa False."""
    if index_csv.exists():
        # önceki indeksi string kimliklerle oku (ITW kimlikleri sayı gibi görünür)
        old = pd.read_csv(index_csv, dtype={"utt_id": str})
        # sıra ve kimlikler aynıysa aynı çıkarım demektir
        same = len(old) == len(df) and (old["utt_id"].tolist() == df["utt_id"].tolist())
        if same:
            return True
        # farklıysa eski dosyaların üstüne yazmak yerine yeniden başla
        print(f"UYARI: {index_csv.name} mevcut indeksle uyuşmuyor, baştan yazılıyor.", flush=True)
    df.to_csv(index_csv, index=False)
    return False


def open_output(npy_path: Path, progress_path: Path, shape: tuple, dtype: str = "float16",
                resume: bool = True, index_ok: bool = True):
    """(memmap, başlangıç satırı) döndürür. Uygunsa kaldığı yerden devam eder."""
    if resume and index_ok and npy_path.exists() and progress_path.exists():
        # mevcut dosyayı yazılabilir aç ve şeklini kontrol et
        arr = np.load(npy_path, mmap_mode="r+")
        if arr.shape == tuple(shape) and arr.dtype == np.dtype(dtype):
            done = int(json.loads(progress_path.read_text())["done"])
            return arr, min(done, shape[0])
        # Windows: eski memmap acikken dosya yeniden olusturulamaz
        del arr
        gc.collect()
    # sıfırdan oluştur
    arr = np.lib.format.open_memmap(npy_path, mode="w+", dtype=dtype, shape=tuple(shape))
    write_progress(progress_path, 0, shape[0])
    return arr, 0


def write_progress(progress_path: Path, done: int, total: int) -> None:
    # kaç satır bitti; embedding'ler diske flush edildikten SONRA yazılmalı
    progress_path.write_text(json.dumps({"done": int(done), "total": int(total)}))


# --------------------------------------------------------------------------- #
# veri ve model (torch gerekir; importlar fonksiyon içinde)
# --------------------------------------------------------------------------- #
def build_dataset(set_name: str, index: str, root: str | None):
    from src.data.dataset import AudioDataset

    # ASVspoof ve ITW: K1'in protocols.csv'si
    if set_name in PLAIN_SPLITS:
        return AudioDataset(index, splits=set_name)
    # K2'nin augmented train seti
    if set_name == "train_aug":
        from src.augment.index import augmented_train_dataset
        return augmented_train_dataset(root=root)
    # K2'nin bozuk test setleri: deg_<koşul>
    if set_name.startswith("deg_"):
        from src.augment.index import degraded_dataset
        return degraded_dataset(set_name[len("deg_"):], root=root)
    raise ValueError(f"Bilinmeyen set: {set_name}. Seçenekler: {PLAIN_SPLITS}, train_aug, deg_<koşul>")


def load_ssl(model_key: str, device):
    from transformers import AutoModel

    # önceden eğitilmiş modeli indir ve değerlendirme moduna al (dropout / spec-augment kapalı)
    model = AutoModel.from_pretrained(MODELS[model_key]).eval().to(device)
    # dondur: fine-tune edilmiyor
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def embed_batch(model, wave, normalize: bool, use_amp: bool):
    import torch

    # ses [B, 64000] float32, modelin bulunduğu cihaza
    x = wave.to(next(model.parameters()).device).float()
    if normalize:
        # wav2vec2: her sesi sıfır ortalama, birim varyansa getir
        x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-7)
    with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=use_amp):
        # 13 gizli durum: 0 = CNN çıkışı, 1..12 = Transformer katmanları
        out = model(x, output_hidden_states=True)
    # her katmanı zaman ekseninde ortala (float32'de), sonra katman eksenine diz -> [B, 13, 768]
    pooled = torch.stack([h.float().mean(dim=1) for h in out.hidden_states], dim=1)
    return pooled.half().cpu().numpy()


def _collate(batch):
    import torch

    # dalgaları [B, T] yap (kimlik ve etiketler indeks csv'sinden gelir)
    return torch.stack([b["wave"] for b in batch])


def extract_one(model_key: str, set_name: str, args, model=None, device=None) -> None:
    import torch
    from torch.utils.data import DataLoader, Subset

    ds = build_dataset(set_name, args.index, args.root)
    # --limit: hız testi için ilk N ses
    if args.limit:
        ds = limit_dataset(ds, args.limit)
    n = len(ds)

    # --limit çıktılarını gerçek çıktılarla karışmasın diye _debug klasörüne yaz
    out_dir = Path(args.out_dir) / ("_debug" if args.limit else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_path = out_dir / f"{set_name}_{model_key}.npy"
    prog_path = out_dir / f"{set_name}_{model_key}.progress.json"

    # indeks: aynıysa devam edilebilir
    index_ok = write_or_check_index(out_dir / f"{set_name}_index.csv", index_frame(ds), args.resume)
    arr, start = open_output(npy_path, prog_path, (n, N_LAYERS, DIM), resume=args.resume, index_ok=index_ok)
    if start >= n:
        print(f"[{model_key}/{set_name}] zaten tamam ({n:,} ses), atlanıyor.", flush=True)
        return
    print(f"[{model_key}/{set_name}] {n:,} ses, {start:,}. satırdan başlıyor -> {npy_path}", flush=True)

    # kaldığı yerden devam için kalan indeksler (sıra korunur)
    loader = DataLoader(Subset(ds, range(start, n)), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=_collate)
    use_amp = (device.type == "cuda") and not args.no_amp
    pos, t0, bad = start, time.time(), 0
    for i, wave in enumerate(loader):
        emb = embed_batch(model, wave, NORMALIZE[model_key], use_amp)
        # NaN / inf kontrolü (fp16 taşması gibi sorunları erken yakalar)
        bad += int((~np.isfinite(emb)).any(axis=(1, 2)).sum())
        arr[pos: pos + len(emb)] = emb
        pos += len(emb)
        # her 50 batch'te diske yaz, ilerlemeyi kaydet, hız ve kalan süreyi göster
        if i % 50 == 0 or pos >= n:
            arr.flush()
            write_progress(prog_path, pos, n)
            rate = (pos - start) / max(time.time() - t0, 1e-6)
            print(f"  {pos:,}/{n:,}  {rate:.1f} ses/sn  kalan ~{(n - pos) / max(rate, 1e-6) / 60:.1f} dk", flush=True)
    arr.flush()
    write_progress(prog_path, pos, n)
    mb = npy_path.stat().st_size / 1e6
    print(f"[{model_key}/{set_name}] bitti: {n:,} ses, {mb:.0f} MB, NaN/inf'li ses: {bad}", flush=True)
    if bad:
        print("  UYARI: bazı sesler NaN/inf içeriyor; --no-amp ile tekrar deneyin.", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--set", nargs="+", required=True,
                    help="train dev eval itw train_aug deg_<koşul> (birden fazla verilebilir)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--index", default="data_index/protocols.csv")
    ap.add_argument("--root", default=None, help="K2 dataset kökü (genelde gerekmez, /kaggle/input'ta bulunur)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="hız testi: ilk N ses (_debug klasörüne yazar)")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="sıfırdan başla")
    ap.add_argument("--no-amp", action="store_true", help="fp16 autocast'i kapat")
    args = ap.parse_args(argv)

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}, model: {MODELS[args.model]}", flush=True)
    # modeli bir kez yükle, tüm setlerde kullan
    model = load_ssl(args.model, device)
    for set_name in args.set:
        extract_one(args.model, set_name, args, model=model, device=device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
