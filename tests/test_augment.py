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


def test_index_helpers_find_root_and_fix_paths():
    import tempfile
    from src.augment.index import load_degraded_index, load_train_aug_index
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "ds" / "sub"
        for c in ("clean", "gsm"):
            (root / c).mkdir(parents=True)
            (root / c / "u1.flac").touch()
        pd.DataFrame({"utt_id": ["u1", "u1"], "path": ["/baska/makine/x.flac"] * 2, "label": [1, 1],
                      "relpath": ["clean/u1.flac", "gsm/u1.flac"], "condition": ["clean", "gsm"]}
                     ).to_csv(root / "degraded_index.csv", index=False)
        df = load_degraded_index("gsm", root=Path(t))              # kök alt klasörde bile bulunur
        assert len(df) == 1 and df["path"].iloc[0] == str(root / "gsm" / "u1.flac")
        assert len(load_degraded_index(root=root)) == 2
        try:
            load_degraded_index("yok", root=root)
            assert False
        except ValueError as e:
            assert "mevcut koşullar" in str(e)
        try:
            load_train_aug_index(root=root)
            assert False
        except FileNotFoundError:
            pass


def _silence_then_burst(sil=8000):
    rng = np.random.default_rng(0)
    x = np.zeros(N, dtype=np.float32)
    seg = np.arange(N - sil) / 16000
    burst = sum(np.sin(2 * np.pi * f * seg) / k for k, f in enumerate([180, 360, 540, 900, 1500, 2400], 1)) * 0.15
    x[sil:] = burst * np.minimum(1, seg / 0.02) + 0.01 * rng.standard_normal(len(seg))
    return x


def _onset(y, ref):
    return int(np.argmax(np.abs(y) > 0.2 * np.abs(ref).max()))


def test_codecs_keep_leading_silence_aligned():
    """Baştaki sessizlik süresi ASVspoof'ta bilinen bir kısayol: codec bunu kaydırmamalı (±10 örnek)."""
    if not _ffmpeg_ok("libmp3lame", "libopus"):
        print("  (atlandı: ffmpeg yok)")
        return
    x = _silence_then_burst()
    ref = _onset(x, x)
    for name, y in [("mp3_16", codec.mp3(x, 16)), ("mp3_32", codec.mp3(x, 32))]:
        assert abs(_onset(y, x) - ref) <= 10, (name, _onset(y, x), ref)       # MP3: hizalanmış olmalı
    others = [("opus_12", codec.opus(x, 12))]
    if _ffmpeg_ok("libgsm"):
        others.append(("gsm", codec.gsm(x)))
    for name, y in others:                                                    # sistematik gecikme yok (<2 ms)
        assert abs(_onset(y, x) - ref) <= 30, (name, _onset(y, x), ref)


def test_mp3_delay_constant_matches_measured_lag():
    """Gürültüde çapraz korelasyon belirsizliksiz: gerçek gecikme MP3_DELAY ile aynı olmalı."""
    if not _ffmpeg_ok("libmp3lame"):
        print("  (atlandı: ffmpeg yok)")
        return
    from scipy.signal import correlate
    saved = codec.MP3_DELAY
    try:
        codec.MP3_DELAY = 0                                                    # hizalamasız çıktıyı ölç
        for seed in range(3):
            x = (0.1 * np.random.default_rng(seed).standard_normal(N)).astype(np.float32)
            y = codec._roundtrip(x, ["-c:a", "libmp3lame", "-b:a", "32k"], "mp3")
            c = correlate(y.astype(float), x.astype(float), mode="full", method="fft")
            assert int(np.argmax(c)) - (N - 1) == saved, seed
    finally:
        codec.MP3_DELAY = saved


def test_random_augment_workers_get_different_streams():
    x = _speechlike()
    aug = RandomAugment(0)
    outs = {}
    for wid in (0, 1):
        RandomAugment._worker_info = staticmethod(lambda wid=wid: (wid, 1234 + wid))
        a = RandomAugment(0)
        outs[wid] = [a.apply(x, a._current_rng())[1] for _ in range(12)]
        again = [a.apply(x, a._current_rng())[1] for _ in range(3)]
        assert again != outs[wid][:3] or len(set(outs[wid])) > 1      # akış ilerliyor, aynı değeri tekrarlamıyor
    RandomAugment._worker_info = staticmethod(lambda: None)
    assert outs[0] != outs[1]                                        # worker'lar farklı bozulma dizisi üretir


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
