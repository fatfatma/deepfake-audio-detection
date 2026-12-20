"""K5 testleri: metrikler (sentetik veriyle) ve değerlendirme pipeline'ı (sahte önbellek + sahte checkpoint).

Çalıştırma: py tests\\test_eval.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import compute_auc, compute_eer, eer_and_threshold, macro_f1, per_attack, summarize


def brute_eer(labels, scores):
    """Referans: her eşiği tek tek dener, |FAR-FRR| en küçük noktadaki ortalamayı alır."""
    labels, scores = np.asarray(labels), np.asarray(scores, float)
    best = None
    for t in np.concatenate([np.unique(scores), [np.inf]]):
        far = np.mean(scores[labels == 0] >= t)   # spoof'u gerçek sanma
        frr = np.mean(scores[labels == 1] < t)    # gerçeği reddetme
        if best is None or abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2)
    return best[1]


# --------------------------------------------------------------------------- #
# metrics.py
# --------------------------------------------------------------------------- #
def test_perfect_and_reversed():
    y = [0, 0, 0, 1, 1]
    assert compute_eer(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == 0.0
    assert compute_auc(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == 1.0
    assert abs(compute_eer(y, [0.9, 0.8, 0.7, 0.2, 0.1]) - 1.0) < 1e-9


def test_hand_computed():
    # 4 gerçek, 4 sahte; birer tane karışık -> eşik 0.5 civarında FAR = FRR = 1/4
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.7, 0.3, 0.6, 0.2, 0.1, 0.05]
    assert abs(compute_eer(y, s) - 0.25) < 1e-9


def test_matches_brute_force():
    rng = np.random.default_rng(0)
    for n_b, n_s, sep in [(200, 1800, 1.0), (50, 500, 2.5), (300, 300, 0.2)]:
        y = np.r_[np.ones(n_b), np.zeros(n_s)].astype(int)
        s = np.r_[rng.normal(sep, 1, n_b), rng.normal(0, 1, n_s)]
        assert abs(compute_eer(y, s) - brute_eer(y, s)) < 0.01, (n_b, n_s, sep)


def test_label_convention():
    # yüksek skor = gerçek. Skor işareti ters çevrilirse EER ~ 1 - EER olmalı
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(500), np.zeros(500)].astype(int)
    s = np.r_[rng.normal(1.5, 1, 500), rng.normal(0, 1, 500)]
    e = compute_eer(y, s)
    assert e < 0.3 and abs(compute_eer(y, -s) - (1 - e)) < 0.02


def test_random_scores_near_half():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 20000)
    assert abs(compute_eer(y, rng.random(20000)) - 0.5) < 0.02


def test_threshold_and_f1():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1])
    eer, t = eer_and_threshold(y, s)
    assert eer == 0.0 and 0.4 < t <= 0.6
    assert macro_f1(y, s, t) == 1.0
    assert macro_f1(y, s, 0.95) < 0.5          # her şeye "sahte" denirse F1 düşer


def test_per_attack():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    a = np.array(["bonafide"] * 4 + ["A07", "A07", "A08", "A08"])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.95, 0.85])   # A07 kolay, A08 zor
    r = per_attack(y, s, a)
    assert set(r) == {"A07", "A08"}
    assert r["A07"]["eer_pct"] == 0.0 and r["A08"]["eer_pct"] > 40
    assert r["A07"]["n"] == 6 and r["A07"]["n_bonafide"] == 4


def test_summarize_and_errors():
    out = summarize([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], threshold=0.5)
    assert out["n"] == 4 and out["eer_pct"] == 0.0 and out["f1_macro"] == 1.0
    assert np.isnan(summarize([0, 1], [0.1, 0.9])["f1_macro"])
    for bad in ([[1, 1], [0.1, 0.2]], [[0, 2], [0.1, 0.2]], [[0, 1], [0.1, np.nan]]):
        try:
            compute_eer(*bad)
            raise AssertionError("hata beklenirdi")
        except ValueError:
            pass


# --------------------------------------------------------------------------- #
# evaluate.py (torch gerekir; yoksa atlanır)
# --------------------------------------------------------------------------- #
def _have_torch():
    try:
        import torch, torchaudio, torchvision  # noqa: F401
        return True
    except ImportError:
        return False


def _fake_cache(d: Path, split: str, name: str, shape, n=40, attacks=("A07", "A08")):
    labels = np.array([1] * (n // 4) + [0] * (n - n // 4))
    att = ["bonafide"] * (n // 4) + [attacks[i % len(attacks)] for i in range(n - n // 4)]
    rng = np.random.default_rng(len(split))
    x = rng.normal(size=(n, *shape)).astype(np.float16)
    x[labels == 1] += 0.5   # gerçeklere küçük bir kaydırma
    np.save(d / f"{split}_{name}.npy", x)
    pd.DataFrame({"utt_id": [f"{split}_{i}" for i in range(n)], "label": labels, "attack": att}) \
        .to_csv(d / f"{split}_index.csv", index=False)


def test_evaluate_ssl_end_to_end():
    if not _have_torch():
        print("   (torch yok, atlandı)")
        return
    import torch
    from src.evaluate import evaluate
    from src.models.ssl_head import build_ssl_head
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        for s in ["dev", "eval", "deg_clean", "deg_mp3_16", "deg_noise_5"]:
            _fake_cache(d, s, "hubert", (13, 768))
        _fake_cache(d, "itw", "hubert", (13, 768), attacks=("itw_spoof",))
        args = dict(num_layers=13, dim=768, hidden=16, dropout=0.0)
        cfg = {"exp_id": "hubert_aug", "seed": 2, "data": {"train_split": "train_aug", "feature_name": "hubert"},
               "model": {"name": "ssl_head", "args": args}}
        torch.save({"model": build_ssl_head(**args).state_dict(), "cfg": cfg}, d / "h.pt")
        df = evaluate(d / "h.pt", d, out_dir=d / "res", num_workers=0, device="cpu")
        assert (d / "res" / "hubert_aug_seed2.csv").exists()
        assert df["model"].eq("hubert").all() and df["train_data"].eq("aug").all() and df["seed"].eq(2).all()
        sets = list(dict.fromkeys(df["set"]))
        assert sets == ["dev", "eval", "itw", "deg_clean", "deg_mp3_16", "deg_noise_5"], sets
        assert set(df.loc[df["set"] == "eval", "attack"]) == {"all", "A07", "A08"}
        assert set(df.loc[df["set"] == "itw", "attack"]) == {"all"}
        dc = df[df["set"] == "deg_clean"]
        assert (dc["delta_eer"] == 0).all() and df.loc[df["set"] == "eval", "delta_eer"].isna().all()
        assert df["f1_macro"].notna().all() and df["threshold"].nunique() == 1


def test_evaluate_cnn_raw_degraded():
    """CNN: dev/eval önbellekten, deg_* ham sesten (K2'nin indeks formatı) anlık Log-Mel ile."""
    if not _have_torch():
        print("   (torch yok, atlandı)")
        return
    import soundfile as sf
    import torch
    from src.evaluate import evaluate
    from src.models.resnet import build_resnet18
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        cache, deg = d / "logmel", d / "deg"
        cache.mkdir(); deg.mkdir()
        for s in ["dev", "eval"]:
            _fake_cache(cache, s, "logmel", (80, 401), n=16)
        rows, rng = [], np.random.default_rng(0)
        for cond in ["noise_5", "clean", "mp3_16"]:          # sıra karışık: çıktı sıralı olmalı
            (deg / cond).mkdir()
            for i in range(8):
                lab = 1 if i < 3 else 0
                rel = f"{cond}/u{i}.wav"
                sf.write(deg / rel, (0.1 * rng.normal(size=20000)).astype(np.float32), 16000)
                rows.append({"utt_id": f"u{i}", "path": "/yok/" + rel, "label": lab,
                             "attack": "bonafide" if lab else ("A07", "A10")[i % 2], "split": "eval",
                             "speaker": "s", "dataset": "asvspoof2019_la", "relpath": rel,
                             "condition": cond, "detail": cond})
        pd.DataFrame(rows).to_csv(deg / "degraded_index.csv", index=False)
        cfg = {"exp_id": "cnn_clean", "seed": 1, "data": {"train_split": "train"},
               "model": {"name": "resnet18", "pretrained": False}}
        torch.save({"model": build_resnet18(pretrained=False).state_dict(), "cfg": cfg}, d / "c.pt")
        df = evaluate(d / "c.pt", cache, deg_root=deg, out_dir=d / "res", scores_dir=d / "sc",
                      num_workers=0, device="cpu")
        sets = list(dict.fromkeys(df["set"]))
        assert sets == ["dev", "eval", "deg_clean", "deg_mp3_16", "deg_noise_5"], sets
        assert df["model"].eq("cnn").all() and df["train_data"].eq("clean").all()
        assert (d / "sc" / "cnn_clean_seed1_deg_mp3_16.csv").exists()
        assert set(df.loc[df["set"] == "deg_mp3_16", "attack"]) == {"all", "A07", "A10"}


def test_gradcam_runs():
    """Grad-CAM: CAM şekli/aralığı doğru, analiz grafikleri ve profil CSV'si üretiliyor."""
    if not _have_torch():
        print("   (torch yok, atlandı)")
        return
    import torch
    from src.gradcam import GradCAM, analyze, mel_center_hz
    from src.models.resnet import build_resnet18
    m = build_resnet18(pretrained=False).eval()
    cam, lg = GradCAM(m, "layer3")(torch.randn(3, 80, 401), torch.tensor([0, 1, 1]))
    assert cam.shape == (3, 80, 401) and float(cam.min()) >= 0 and float(cam.max()) <= 1 + 1e-6
    hz = mel_center_hz()
    assert len(hz) == 80 and 0 < hz[0] < 100 and 7000 < hz[-1] < 8000
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        _fake_cache(d, "eval", "logmel", (80, 401), n=16)
        cfg = {"exp_id": "cnn_clean", "seed": 1, "data": {"train_split": "train"},
               "model": {"name": "resnet18", "pretrained": True}}
        torch.save({"model": m.state_dict(), "cfg": cfg}, d / "c.pt")
        analyze(d / "c.pt", d, conditions=[], n=16, out_dir=d / "fig", num_workers=0, device="cpu")
        # rastgele model: doğru sınıflanan olmayabilir; çökmeden bitmesi ve CSV yazması yeterli
        assert (d / "fig" / "gradcam_cnn_clean_seed1_profiles.csv").exists()


def test_evaluate_many_matches_single():
    """Birlikte değerlendirme (veri bir kez okunur) = tek tek değerlendirme; skip_existing çalışır."""
    if not _have_torch():
        print("   (torch yok, atlandı)")
        return
    import soundfile as sf
    import torch
    from src.evaluate import evaluate, evaluate_many
    from src.models.resnet import build_resnet18
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        cache, deg = d / "logmel", d / "deg"
        cache.mkdir(); deg.mkdir()
        for sname in ["dev", "eval"]:
            _fake_cache(cache, sname, "logmel", (80, 401), n=16)
        rows, rng = [], np.random.default_rng(0)
        for cond in ["clean", "gsm"]:
            (deg / cond).mkdir()
            for i in range(8):
                lab = 1 if i < 3 else 0
                rel = f"{cond}/u{i}.wav"
                sf.write(deg / rel, (0.1 * rng.normal(size=20000)).astype(np.float32), 16000)
                rows.append({"utt_id": f"u{i}", "path": "/yok/" + rel, "label": lab,
                             "attack": "bonafide" if lab else ("A07", "A10")[i % 2], "split": "eval",
                             "speaker": "s", "dataset": "asvspoof2019_la", "relpath": rel,
                             "condition": cond, "detail": cond})
        pd.DataFrame(rows).to_csv(deg / "degraded_index.csv", index=False)
        cks = []
        for exp, cmn, seed in [("cnn_clean", False, 1), ("cnn_cmn_clean", True, 3)]:
            cfg = {"exp_id": exp, "seed": seed, "data": {"train_split": "train"},
                   "model": {"name": "resnet18", "pretrained": False, "cmn": cmn}}
            torch.save({"model": build_resnet18(pretrained=False, cmn=cmn).state_dict(), "cfg": cfg},
                       d / f"{exp}_seed{seed}.pt")
            cks.append(d / f"{exp}_seed{seed}.pt")
        many = evaluate_many(cks, cache, deg_root=deg, out_dir=d / "many", num_workers=0, device="cpu")
        assert set(many) == {"cnn_clean_seed1.pt", "cnn_cmn_clean_seed3.pt"}
        for ck in cks:
            one = evaluate(ck, cache, deg_root=deg, out_dir=d / "one", num_workers=0, device="cpu")
            a = many[ck.name].drop(columns="date").reset_index(drop=True)
            b = one.drop(columns="date").reset_index(drop=True)
            pd.testing.assert_frame_equal(a, b)
        assert evaluate_many(cks, cache, deg_root=deg, out_dir=d / "many", num_workers=0, device="cpu",
                             skip_existing=True) == {}
        # süre sınırı: 0 dakika -> ilk setten önce durur; bir set sonra durursa o set kaydedilmiş olur
        part = evaluate_many(cks[:1], cache, sets=["dev", "eval", "deg"], deg_root=deg, out_dir=d / "part",
                             num_workers=0, device="cpu", max_minutes=0.0)
        df = next(iter(part.values()))
        assert set(df["set"]) == {"dev"} and (d / "part" / "cnn_clean_seed1.csv").exists()


def test_cnn_cmn_meta_and_eval():
    """CMN'li CNN: ayrı model adı (cnn_cmn), deg_* yine ham sesten Log-Mel ile değerlendirilir."""
    if not _have_torch():
        print("   (torch yok, atlandı)")
        return
    import torch
    from src.evaluate import evaluate, experiment_meta, is_cnn
    from src.models.resnet import build_resnet18
    base = {"exp_id": "cnn_cmn_aug", "seed": 2, "data": {"train_split": "train_aug"}}
    m = experiment_meta({**base, "model": {"name": "resnet18", "cmn": True}})
    assert m["model"] == "cnn_cmn" and m["train_data"] == "aug" and is_cnn(m)
    assert experiment_meta({**base, "model": {"name": "resnet18"}})["model"] == "cnn"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        _fake_cache(d, "dev", "logmel", (80, 401), n=16)
        _fake_cache(d, "eval", "logmel", (80, 401), n=16)
        cfg = {**base, "model": {"name": "resnet18", "pretrained": True, "cmn": True}}
        torch.save({"model": build_resnet18(pretrained=False, cmn=True).state_dict(), "cfg": cfg}, d / "c.pt")
        df = evaluate(d / "c.pt", d, sets=["dev", "eval"], out_dir=d / "res", num_workers=0, device="cpu")
        assert df["model"].eq("cnn_cmn").all() and (d / "res" / "cnn_cmn_aug_seed2.csv").exists()


def test_compare_gradcam_band_energy_sign():
    """compare_gradcam: eval'de sahtenin üst bandı güçlü, itw'de zayıf -> fark işaretleri doğru; itw Grad-CAM çalışır."""
    if not _have_torch():
        print("   (torch yok, atlandı)")
        return
    import importlib.util
    import torch
    from src.gradcam import analyze, mel_center_hz
    from src.models.resnet import build_resnet18
    spec = importlib.util.spec_from_file_location("compare_gradcam", ROOT / "scripts" / "compare_gradcam.py")
    cg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cg)
    hi = mel_center_hz() > 4000
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        for split, sign in (("eval", +1), ("itw", -1)):
            _fake_cache(d, split, "logmel", (80, 401), n=16)
            x = np.load(d / f"{split}_logmel.npy").astype(np.float32)
            lab = pd.read_csv(d / f"{split}_index.csv")["label"].values
            x[np.ix_(lab == 0, hi)] += sign * 2.0      # sahte seslerin üst bandı
            np.save(d / f"{split}_logmel.npy", x.astype(np.float16))
        e_eval, e_itw = cg.band_energy(d, "eval", 16), cg.band_energy(d, "itw", 16)
        assert (e_eval[0] - e_eval[1])[hi].mean() > 1 and (e_itw[0] - e_itw[1])[hi].mean() < -1
        cfg = {"exp_id": "cnn_cmn_clean", "seed": 1, "data": {"train_split": "train"},
               "model": {"name": "resnet18", "pretrained": False, "cmn": True}}
        torch.save({"model": build_resnet18(pretrained=False, cmn=True).state_dict(), "cfg": cfg}, d / "c.pt")
        analyze(d / "c.pt", d, conditions=[], n=16, out_dir=d / "gc", num_workers=0, device="cpu",
                layer="layer3", eval_set="itw", all_samples=True)
        pf = d / "gc" / "gradcam_cnn_cmn_clean_seed1_layer3_itw_profiles.csv"
        prof = pd.read_csv(pf)
        assert set(prof["class"]) == {"bonafide", "spoof"} and prof["model"].eq("cnn_cmn").all()
        assert prof["n"].sum() == 12 and prof["samples"].eq("all").all()   # 4 gerçek + 8 sahte, yanlışlar dahil
        assert cg.main(["--logmel-dir", str(d), "--profiles", str(pf), "--n", "16",
                        "--out", str(d / "gc" / "cmp")]) == 0
        assert (d / "gc" / "cmp.png").exists() and (d / "gc" / "cmp_band_energy.csv").exists()


def test_make_tables_legacy_and_new():
    """make_tables: eski eval_ssl formatı (ckpt adından) + yeni format; ΔEER yeniden hesaplanır."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        rows = []
        for seed, base in [(1, 2.0), (2, 2.2)]:
            for s, e in [("eval", 1.5), ("itw", 20.0), ("deg_clean", base), ("deg_noise_5", base + 10)]:
                # eski formatta eval/itw için anlamsız delta_eer de yazılmış olabilir
                rows.append({"ckpt": f"hubert_clean_seed{seed}.pt", "set": s, "n": 10, "eer_pct": e,
                             "auc": 0.99, "delta_eer": 99.0})
        pd.DataFrame(rows).to_csv(d / "old.csv", index=False)
        new = pd.DataFrame([{"exp_id": "cnn_aug", "model": "cnn", "train_data": "aug", "seed": 1, "set": s,
                             "condition": "x", "attack": a, "n": 10, "eer_pct": e, "auc": 0.9, "f1_macro": 0.8}
                            for s, a, e in [("eval", "all", 3.0), ("eval", "A07", 1.0), ("eval", "A17", 9.0),
                                            ("deg_clean", "all", 3.0), ("deg_noise_5", "all", 4.0)]])
        new.to_csv(d / "cnn_aug_seed1.csv", index=False)
        df = mt.load_results([str(d / "old.csv"), str(d / "cnn_aug_seed1.csv")])
        h = df[(df.model == "hubert")]
        assert set(h.seed) == {1, 2} and (h.train_data == "clean").all()
        assert h.loc[h.set == "eval", "delta_eer"].isna().all()          # 99 atıldı
        assert (h.loc[h.set == "deg_noise_5", "delta_eer"] == 10).all()
        assert mt.main(["--inputs", str(d / "old.csv"), str(d / "cnn_aug_seed1.csv"), "--out-dir", str(d)]) == 0
        t1 = pd.read_csv(d / "tables" / "table1_main.csv")
        assert t1.iloc[0, 0].startswith("CNN") and "1.50 ± 0.00" in t1.iloc[1].values
        assert mt._CKPT_RE.search("cnn_cmn_clean_seed1.pt").group("model") == "cnn_cmn"
        assert (d / "tables" / "table3_attacks.tex").exists() and (d / "figures" / "fig1_robustness.png").exists()


def main():
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
    print("Tüm K5 testleri geçti.")


if __name__ == "__main__":
    main()
