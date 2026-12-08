"""Veri katmanı testleri:  python -m pytest tests/  (ya da: python tests/test_data.py)"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.dataset import class_weights, fix_length, read_index, sample_weights
from src.data.protocols import build_asvspoof_index, build_itw_index


def _make_fake_asvspoof(root: Path):
    """Gerçek klasör yapısını taklit eden küçük sahte veri seti."""
    prot = root / "LA" / "ASVspoof2019_LA_cm_protocols"
    prot.mkdir(parents=True)
    spec = {
        "train": ("trn", "T", ["A01", "A02"]),
        "dev": ("trl", "D", ["A03"]),
        "eval": ("trl", "E", ["A07", "A19"]),
    }
    for split, (suffix, code, attacks) in spec.items():
        flac = root / "LA" / f"ASVspoof2019_LA_{split}" / "flac"
        flac.mkdir(parents=True)
        lines = []
        for i in range(6):
            utt = f"LA_{code}_{1000 + i}"
            (flac / f"{utt}.flac").touch()
            if i < 2:
                lines.append(f"LA_00{i} {utt} - - bonafide")
            else:
                lines.append(f"LA_00{i} {utt} - {attacks[i % len(attacks)]} spoof")
        (prot / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt").write_text("\n".join(lines) + "\n")
    # protokolde olup dosyası olmayan kayıt -> atılmalı
    with open(prot / "ASVspoof2019.LA.cm.eval.trl.txt", "a") as f:
        f.write("LA_009 LA_E_9999 - A10 spoof\n")


def test_asvspoof_index():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _make_fake_asvspoof(root)
        df = build_asvspoof_index(root)
        assert len(df) == 18
        assert set(df.split) == {"train", "dev", "eval"}
        assert df.groupby("split").label.sum().tolist() == [2, 2, 2]  # her splitte 2 bonafide
        assert (df[df.label == 1].attack == "bonafide").all()
        assert set(df[(df.split == "eval") & (df.label == 0)].attack) == {"A07", "A19"}
        assert "LA_E_9999" not in set(df.utt_id)
        assert df.path.map(lambda p: Path(p).exists()).all()


def test_itw_index():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "release_in_the_wild"
        root.mkdir()
        rows = []
        for i, lab in enumerate(["bona-fide", "spoof", "spoof", "bona-fide"]):
            (root / f"{i}.wav").touch()
            rows.append({"file": f"{i}.wav", "speaker": "Kisi A", "label": lab})
        pd.DataFrame(rows).to_csv(root / "meta.csv", index=False)
        df = build_itw_index(Path(d))
        assert df.label.tolist() == [1, 0, 0, 1]
        assert df.attack.tolist() == ["bonafide", "itw_spoof", "itw_spoof", "bonafide"]
        assert (df.split == "itw").all()


def test_fix_length():
    short = np.arange(10, dtype=np.float32)
    out = fix_length(short, 25)
    assert out.shape == (25,) and out.dtype == np.float32
    assert np.array_equal(out[:10], short) and np.array_equal(out[10:20], short)

    long = np.arange(100, dtype=np.float32)
    assert np.array_equal(fix_length(long, 30), long[:30])  # deterministik: baştan
    rng = np.random.default_rng(0)
    crops = {fix_length(long, 30, random_crop=True, rng=rng)[0] for _ in range(20)}
    assert len(crops) > 1  # rastgele kırpma gerçekten değişiyor
    assert fix_length(np.array([], dtype=np.float32), 5).tolist() == [0] * 5


def test_weights():
    labels = [0] * 9 + [1]
    w = class_weights(labels)
    assert np.allclose(w, [10 / 18, 10 / 2])
    sw = sample_weights(labels)
    assert np.isclose(sw[np.array(labels) == 0].sum(), sw[np.array(labels) == 1].sum())


def test_read_index_filters():
    df = pd.DataFrame({
        "utt_id": ["a", "b", "c"], "path": ["x"] * 3, "label": [1, 0, 0],
        "attack": ["bonafide", "A01", "A07"], "split": ["train", "train", "eval"],
        "speaker": ["s"] * 3, "dataset": ["asvspoof2019_la"] * 3,
    })
    assert len(read_index(df, splits="train")) == 2
    assert read_index(df, utt_ids=["c"]).utt_id.tolist() == ["c"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("✓", name)
    print("Tüm testler geçti")
