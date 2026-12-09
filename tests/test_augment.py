"""Augmentation testleri:  python tests/test_augment.py  (ya da pytest tests/)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pandas as pd

from src.augment import RandomAugment, add_noise, codec, get_conditions, measure_snr, rng_for
from src.augment.noise import pink_noise

N = 64_000


def _speechlike(scale=0.1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / 16000
    return (scale * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 1100 * t)
                     + 0.05 * rng.standard_normal(N))).astype(np.float32)


def test_snr_is_accurate_for_all_levels_and_kinds():
    for scale in (0.01, 0.5):                       # sessiz ve yüksek sesli kayıt aynı SNR'ı vermeli
        x = _speechlike(scale)
        for kind in ("white", "pink"):
            for snr in (20, 10, 5):
                y = add_noise(x, snr, kind, np.random.default_rng(1))
                assert y.shape == x.shape and y.dtype == np.float32
                assert abs(measure_snr(x, y) - snr) < 0.1, (scale, kind, snr)


def test_silence_is_untouched():
    z = np.zeros(N, dtype=np.float32)
    assert np.array_equal(add_noise(z, 10, "white"), z)


def test_pink_noise_power_falls_like_1_over_f():
    p = np.abs(np.fft.rfft(pink_noise(2**18, np.random.default_rng(0)))) ** 2
    f = np.fft.rfftfreq(2**18)
    lo = p[(f > 0.01) & (f < 0.02)].mean()
    hi = p[(f > 0.04) & (f < 0.08)].mean()          # frekans ~4x -> 1/f güç spektrumunda ~6 dB düşüş
    ratio_db = 10 * np.log10(lo / hi)
    assert 4.5 < ratio_db < 7.5, ratio_db


def test_noise_is_deterministic_with_seed():
    x = _speechlike()
    a = add_noise(x, 10, "pink", rng_for("LA_E_1", 42))
    b = add_noise(x, 10, "pink", rng_for("LA_E_1", 42))
    assert np.array_equal(a, b)


def test_g711_fallback_properties():
    x = _speechlike()
    y = codec.g711(x)
    assert y.shape == x.shape and np.isfinite(y).all()
    spec = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(N, 1 / 16000)
    assert spec[f > 4200].sum() < 1e-3 * spec.sum()  # 8 kHz örnekleme -> 4 kHz üstü yok


def _ffmpeg_ok(*encs):
    try:
        codec.ffmpeg_path()
    except RuntimeError:
        return False
    return all(codec.has_encoder(e) for e in encs)


def test_codecs_roundtrip_if_ffmpeg_available():
    if not _ffmpeg_ok("libmp3lame", "libopus"):
        print("  (atlandı: ffmpeg/libmp3lame/libopus yok)")
        return
    x = _speechlike()
    for name, y in [("mp3_16", codec.mp3(x, 16)), ("mp3_32", codec.mp3(x, 32)), ("opus_12", codec.opus(x, 12)),
                    ("telephone", codec.telephone(x))]:
        assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all(), name
        assert not np.allclose(y, x), f"{name}: ses değişmedi"
        assert np.abs(y).max() > 0.01, f"{name}: sessiz çıktı"


def test_conditions_cover_the_8_planned_ones_and_run():
    conds = get_conditions()
    assert len(conds) == 8 and list(conds)[0] == "clean"
    assert {"mp3_16", "mp3_32", "opus_12", "noise_20", "noise_10", "noise_5"} <= set(conds)
    x = _speechlike()
    for name, fn in conds.items():
        if name.startswith(("mp3", "opus", "gsm")) and not _ffmpeg_ok("libmp3lame", "libopus"):
            continue
        y, detail = fn(x, rng_for(f"u|{name}", 42))
        assert y.shape == x.shape and isinstance(detail, str), name


def test_random_augment_reproducible_and_mixed():
    if not _ffmpeg_ok("libmp3lame", "libopus"):
        print("  (atlandı: ffmpeg yok)")
        return
    x = _speechlike()
    kinds, outs = [], []
    for i in range(40):
        y, d = RandomAugment(0).apply(x, rng_for(f"u{i}", 42))
        y2, d2 = RandomAugment(0).apply(x, rng_for(f"u{i}", 42))
        assert d == d2 and np.array_equal(y, y2) and y.shape == x.shape
        kinds.append(d.split("@")[0])
    codec_frac = np.mean([k in ("mp3", "opus", "gsm", "g711") for k in kinds])
    assert 0.3 < codec_frac < 0.7, codec_frac          # ~%50 codec / %50 gürültü
    assert {"white", "pink"} <= set(kinds)


def test_eval_subset_is_balanced_deterministic_and_proportional():
    from make_eval_subset import make_subset
    rows = []
    sizes = {"A07": 400, "A08": 400, "A16": 200, "A19": 100}
    for a, n in sizes.items():
        rows += [(f"{a}_{i}", 0, a, "eval") for i in range(n)]
    rows += [(f"B_{i}", 1, "bonafide", "eval") for i in range(300)]
    rows += [("T_1", 0, "A01", "train")]
    df = pd.DataFrame(rows, columns=["utt_id", "label", "attack", "split"])
    a = make_subset(df, 100, 400, 42)
    b = make_subset(df, 100, 400, 42)
    c = make_subset(df, 100, 400, 7)
    assert a["utt_id"].tolist() == b["utt_id"].tolist()          # aynı seed -> aynı liste
    assert a["utt_id"].tolist() != c["utt_id"].tolist()
    assert len(a) == 500 and (a.label == 1).sum() == 100 and (a.split == "eval").all()
    vc = a[a.label == 0]["attack"].value_counts()
    assert vc.sum() == 400
    for att, n in sizes.items():                                  # her saldırı, tam orantısal payın ±1'i içinde
        assert abs(vc[att] - n / 1100 * 400) < 1.0, (att, vc[att])


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"OK    {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL  {name}: {e!r}")
    sys.exit(1 if fails else 0)
