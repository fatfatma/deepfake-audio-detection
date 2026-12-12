"""K4 testleri. Çalıştırma: py tests\\test_ssl.py   (torch yoksa başlık testleri atlanır)"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# script'i dosya yolundan yükle (scripts/ paket değil)
spec = importlib.util.spec_from_file_location("extract_embeddings", ROOT / "scripts" / "extract_embeddings.py")
ee = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ee)


class FakeDS:
    # AudioDataset'in kullandığımız alanlarını taklit eder
    def __init__(self, n):
        self._utts = [str(i) for i in range(n)]
        self._labels = [i % 2 for i in range(n)]
        self._attacks = ["bonafide" if i % 2 else "A07" for i in range(n)]
        self._paths = [f"/x/{i}.flac" for i in range(n)]
        self.df = pd.DataFrame({"utt_id": self._utts})


def test_limit_and_index():
    ds = ee.limit_dataset(FakeDS(10), 4)
    assert len(ds._utts) == len(ds._paths) == len(ds.df) == 4
    df = ee.index_frame(ds)
    assert list(df.columns) == ["utt_id", "label", "attack"] and len(df) == 4


def test_resume_logic():
    # ignore_cleanup_errors: Windows'ta memmap kapanmadan geçici klasör silinemeyebilir
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        df = ee.index_frame(FakeDS(6))
        # ilk seferde indeks yok -> False (sıfırdan)
        assert ee.write_or_check_index(d / "s_index.csv", df, True) is False
        # aynı indeks -> True (devam edilebilir)
        assert ee.write_or_check_index(d / "s_index.csv", df, True) is True
        npy, prog = d / "s_m.npy", d / "s_m.progress.json"
        arr, start = ee.open_output(npy, prog, (6, 13, 768))
        assert start == 0 and arr.shape == (6, 13, 768) and arr.dtype == np.float16
        # 3 satır yaz ve ilerlemeyi kaydet
        arr[:3] = 1.5
        arr.flush()
        ee.write_progress(prog, 3, 6)
        del arr
        # yeniden aç: 3. satırdan devam, eski veri korunmuş
        arr2, start2 = ee.open_output(npy, prog, (6, 13, 768))
        assert start2 == 3 and float(arr2[0, 0, 0]) == 1.5
        del arr2
        # --no-resume: sıfırdan
        m3, start3 = ee.open_output(npy, prog, (6, 13, 768), resume=False)
        assert start3 == 0
        del m3  # Windows: memmap açıkken dosya yeniden oluşturulamaz
        # farklı şekil -> sıfırdan
        m4, start4 = ee.open_output(npy, prog, (8, 13, 768))
        assert start4 == 0
        del m4
        # indeks değiştiyse devam edilmez
        ee.write_progress(prog, 3, 8)
        m5, start5 = ee.open_output(npy, prog, (8, 13, 768), index_ok=False)
        assert start5 == 0
        del m5
        # farklı indeks yazılır ve False döner
        assert ee.write_or_check_index(d / "s_index.csv", ee.index_frame(FakeDS(8)), True) is False
        assert json.loads(prog.read_text())["done"] == 0


def test_cached_dataset_reads_embeddings():
    try:
        from src.data.dataset import CachedFeatureDataset
    except Exception as e:  # torch yok
        print("  atlandı (torch yok):", type(e).__name__)
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        ds = FakeDS(5)
        ee.index_frame(ds).to_csv(d / "dev_index.csv", index=False)
        arr, _ = ee.open_output(d / "dev_wav2vec2.npy", d / "p.json", (5, 13, 768))
        arr[:] = 0.5
        arr.flush()
        del arr
        c = CachedFeatureDataset(d, split="dev", name="wav2vec2")
        assert tuple(c[0]["feat"].shape) == (13, 768) and c.class_weights().shape == (2,)


def test_head():
    try:
        import torch
        from src.models.ssl_head import SSLHead, build_ssl_head
    except ImportError:
        print("  atlandı (torch yok)")
        return
    m = build_ssl_head()
    x = torch.randn(4, 13, 768).half()  # fp16 girdi
    y = m(x)
    assert y.shape == (4, 2)
    # başlangıçta katman ağırlıkları eşit ve toplam 1
    w = m.layer_weights()
    assert w.shape == (13,) and abs(float(w.sum()) - 1) < 1e-5 and float(w.max() - w.min()) < 1e-6
    # gradyan katman ağırlıklarına akıyor mu?
    torch.nn.functional.cross_entropy(y, torch.tensor([0, 1, 0, 1])).backward()
    assert m.layer_logits.grad is not None and m.layer_logits.grad.abs().sum() > 0
    # tek katman modu
    assert SSLHead(only_layer=5)(x).shape == (4, 2)
    # yanlış şekil anlaşılır hata vermeli
    try:
        m(torch.randn(4, 12, 768))
        raise AssertionError("hata beklenirdi")
    except ValueError:
        pass


def main():
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
    print("Tüm K4 testleri geçti.")


if __name__ == "__main__":
    main()
