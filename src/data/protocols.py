"""
ASVspoof 2019 LA ve In-the-Wild veri setlerini tek bir indeks CSV'sine çevirir.  (Sahibi: K1)

Çıktı kolonları (ORTAK SÖZLEŞME — değiştirmeden önce ekibe sorun):
    utt_id   : dosya kimliği (uzantısız), örn. LA_T_1138215
    path     : ses dosyasının tam yolu
    label    : 1 = bonafide (gerçek), 0 = spoof (sahte)
    attack   : saldırı kimliği (A01..A19), gerçek sesler için "bonafide",
               In-the-Wild sahte sesleri için "itw_spoof"
    split    : train | dev | eval | itw
    speaker  : konuşmacı kimliği
    dataset  : asvspoof2019_la | in_the_wild

Kullanım:
    python -m src.data.protocols \
        --asvspoof-root /kaggle/input/<asvspoof-dataset> \
        --itw-root /kaggle/input/<in-the-wild-dataset> \
        --out data_index/protocols.csv

Klasör yapısı Kaggle kopyasına göre değişebildiği için yollar sabit yazılmaz:
protocol dosyaları ve ses dosyaları root altında özyinelemeli olarak aranır.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

COLUMNS = ["utt_id", "path", "label", "attack", "split", "speaker", "dataset"]

# protocol dosya adında geçen ifade -> split
_PROTOCOL_PATTERNS = {
    "train": "cm.train.trn",
    "dev": "cm.dev.trl",
    "eval": "cm.eval.trl",
}

AUDIO_EXTS = (".flac", ".wav")


def _index_audio_files(root: Path) -> dict[str, Path]:
    """root altındaki tüm ses dosyalarını {uzantısız_ad: yol} olarak döndürür."""
    files: dict[str, Path] = {}
    for ext in AUDIO_EXTS:
        for p in root.rglob(f"*{ext}"):
            files.setdefault(p.stem, p)
    return files


def find_protocol_files(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for split, pattern in _PROTOCOL_PATTERNS.items():
        # ".LA." filtresi: bazı Kaggle kopyalarında PA (physical access) protokolleri de var
        matches = sorted(
            p for p in root.rglob("*.txt") if pattern in p.name and ".LA." in p.name
        )
        if matches:
            found[split] = matches[0]
    return found


def parse_asvspoof_protocol(protocol_path: Path, split: str) -> pd.DataFrame:
    """Satır biçimi: SPEAKER_ID UTT_ID - SYSTEM_ID KEY  (örn. LA_0079 LA_T_1138215 - - bonafide)."""
    rows = []
    with open(protocol_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"{protocol_path}:{line_no} beklenmeyen satır: {line!r}")
            speaker, utt_id, _, system_id, key = parts
            key = key.lower()
            if key not in ("bonafide", "spoof"):
                raise ValueError(f"{protocol_path}:{line_no} bilinmeyen etiket: {key}")
            label = 1 if key == "bonafide" else 0
            attack = "bonafide" if label == 1 else system_id
            rows.append((utt_id, label, attack, split, speaker))
    return pd.DataFrame(rows, columns=["utt_id", "label", "attack", "split", "speaker"])


def build_asvspoof_index(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    protocols = find_protocol_files(root)
    missing_splits = set(_PROTOCOL_PATTERNS) - set(protocols)
    if missing_splits:
        raise FileNotFoundError(
            f"{root} altında şu protocol dosyaları bulunamadı: {sorted(missing_splits)}"
        )
    print("[asvspoof] protocol dosyaları:")
    for s, p in protocols.items():
        print(f"   {s:5s} -> {p}")

    audio = _index_audio_files(root)
    print(f"[asvspoof] {len(audio):,} ses dosyası bulundu")

    df = pd.concat(
        [parse_asvspoof_protocol(p, s) for s, p in protocols.items()], ignore_index=True
    )
    df["path"] = df["utt_id"].map(lambda u: str(audio[u]) if u in audio else None)
    df["dataset"] = "asvspoof2019_la"

    n_missing = df["path"].isna().sum()
    if n_missing:
        print(f"[asvspoof] UYARI: {n_missing:,} kaydın ses dosyası yok, indeksten çıkarıldı")
        print(df[df["path"].isna()].groupby("split").size().to_string())
        df = df.dropna(subset=["path"])
    return df[COLUMNS]


def _normalize_itw_label(x: str) -> int:
    s = str(x).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if s in ("bonafide", "real", "1"):
        return 1
    if s in ("spoof", "fake", "0"):
        return 0
    raise ValueError(f"In-the-Wild etiketi tanınmadı: {x!r}")


def build_itw_index(root: str | Path) -> pd.DataFrame:
    """In-the-Wild: meta.csv (file, speaker, label) + .wav dosyaları."""
    root = Path(root)
    metas = sorted(root.rglob("meta.csv"))
    if not metas:
        raise FileNotFoundError(f"{root} altında meta.csv bulunamadı")
    meta_path = metas[0]
    print(f"[itw] meta -> {meta_path}")
    meta = pd.read_csv(meta_path)
    meta.columns = [c.strip().lower() for c in meta.columns]
    for col in ("file", "label"):
        if col not in meta.columns:
            raise ValueError(f"meta.csv'de '{col}' kolonu yok; kolonlar: {list(meta.columns)}")

    audio = _index_audio_files(root)
    print(f"[itw] {len(audio):,} ses dosyası bulundu")

    df = pd.DataFrame()
    df["utt_id"] = meta["file"].map(lambda f: Path(str(f)).stem)
    df["path"] = df["utt_id"].map(lambda u: str(audio[u]) if u in audio else None)
    df["label"] = meta["label"].map(_normalize_itw_label)
    df["attack"] = df["label"].map({1: "bonafide", 0: "itw_spoof"})
    df["split"] = "itw"
    df["speaker"] = meta["speaker"].astype(str) if "speaker" in meta.columns else "unknown"
    df["dataset"] = "in_the_wild"

    n_missing = df["path"].isna().sum()
    if n_missing:
        print(f"[itw] UYARI: {n_missing:,} kaydın ses dosyası yok, indeksten çıkarıldı")
        df = df.dropna(subset=["path"])
    return df[COLUMNS]


def summarize(df: pd.DataFrame) -> str:
    t = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    t = t.rename(columns={0: "spoof", 1: "bonafide"})
    t["toplam"] = t.sum(axis=1)
    t["bonafide_oran"] = (t.get("bonafide", 0) / t["toplam"]).round(3)
    return t.to_string()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Veri indeksini (protocols.csv) üretir")
    ap.add_argument("--asvspoof-root", type=str, help="ASVspoof 2019 LA kök klasörü")
    ap.add_argument("--itw-root", type=str, help="In-the-Wild kök klasörü (opsiyonel)")
    ap.add_argument("--out", type=str, default="data_index/protocols.csv")
    args = ap.parse_args(argv)

    if not args.asvspoof_root and not args.itw_root:
        ap.error("en az bir veri kökü verin (--asvspoof-root / --itw-root)")

    parts = []
    if args.asvspoof_root:
        parts.append(build_asvspoof_index(args.asvspoof_root))
    if args.itw_root:
        parts.append(build_itw_index(args.itw_root))
    df = pd.concat(parts, ignore_index=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n{len(df):,} kayıt -> {out}\n")
    print(summarize(df))
    print("\nSaldırı dağılımı (eval):")
    ev = df[df["split"] == "eval"]
    if len(ev):
        print(ev["attack"].value_counts().sort_index().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
