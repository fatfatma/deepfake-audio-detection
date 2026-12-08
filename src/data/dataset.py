"""
Ortak veri sınıfları.  (Sahibi: K1)

ORTAK SÖZLEŞME — her örnek bir sözlük döndürür:
    {
        "wave":   torch.FloatTensor [T]   # 16 kHz, mono, T = 64000 (4 sn)
        "label":  int                     # 1 = bonafide, 0 = spoof
        "attack": str                     # A01..A19 | bonafide | itw_spoof
        "utt_id": str
    }
DataLoader ile batch'lendiğinde "wave" -> [B, T], "label" -> [B], diğerleri liste olur.

Uzunluk sabitleme:
    - train=True  : rastgele 4 sn'lik pencere (her epoch farklı)
    - train=False : baştan 4 sn (deterministik; değerlendirme hep aynı)
    - kısa sesler tekrarlanarak doldurulur (sıfır doldurma yerine; ASVspoof'ta
      sessizlik süresi kendisi bir ipucu olabildiği için literatürde tercih edilen yol)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

try:  # torch'suz ortamda da numpy yardımcıları test edilebilsin
    import torch
    from torch.utils.data import Dataset, WeightedRandomSampler
except ImportError:  # pragma: no cover
    torch = None
    Dataset = object
    WeightedRandomSampler = None

SAMPLE_RATE = 16_000
# In-the-Wild kimlikleri sayı ("0", "1", ...) — pandas bunları int okumasın
ID_DTYPES = {"utt_id": str, "speaker": str}
MAX_LEN = 64_000  # 4 saniye


# --------------------------------------------------------------------------- #
# numpy yardımcıları
# --------------------------------------------------------------------------- #
def fix_length(
    wave: np.ndarray,
    target_len: int = MAX_LEN,
    random_crop: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Sesi tam olarak target_len örneğe getirir (tekrar-doldurma / kırpma)."""
    n = len(wave)
    if n == 0:
        return np.zeros(target_len, dtype=np.float32)
    if n < target_len:
        reps = int(np.ceil(target_len / n))
        return np.tile(wave, reps)[:target_len].astype(np.float32, copy=False)
    if n == target_len:
        return wave.astype(np.float32, copy=False)
    if random_crop:
        rng = rng or np.random.default_rng()
        start = int(rng.integers(0, n - target_len + 1))
    else:
        start = 0
    return wave[start : start + target_len].astype(np.float32, copy=False)


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Ses dosyasını float32 mono olarak okur, gerekirse target_sr'ye örnekler."""
    import soundfile as sf

    wave, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != target_sr:
        if torch is None:
            raise RuntimeError("Yeniden örnekleme için torchaudio gerekli")
        import torchaudio.functional as AF

        wave = AF.resample(torch.from_numpy(wave), sr, target_sr).numpy()
    return wave


def read_index(
    index: str | Path | pd.DataFrame,
    splits: Optional[str | Sequence[str]] = None,
    utt_ids: Optional[Iterable[str] | str | Path] = None,
    datasets: Optional[str | Sequence[str]] = None,
) -> pd.DataFrame:
    """protocols.csv'yi okuyup split / dataset / dosya listesine göre filtreler.

    utt_ids: kimlik listesi ya da her satırda bir utt_id olan txt dosyası
             (örn. K2'nin 10k'lık bozulma alt kümesi).
    """
    df = index.copy() if isinstance(index, pd.DataFrame) else pd.read_csv(index, dtype=ID_DTYPES)
    df["utt_id"] = df["utt_id"].astype(str)
    if splits is not None:
        splits = [splits] if isinstance(splits, str) else list(splits)
        df = df[df["split"].isin(splits)]
    if datasets is not None:
        datasets = [datasets] if isinstance(datasets, str) else list(datasets)
        df = df[df["dataset"].isin(datasets)]
    if utt_ids is not None:
        if isinstance(utt_ids, (str, Path)):
            utt_ids = [l.strip() for l in Path(utt_ids).read_text().splitlines() if l.strip()]
        keep = set(utt_ids)
        df = df[df["utt_id"].isin(keep)]
    if len(df) == 0:
        raise ValueError("Filtre sonrası hiç kayıt kalmadı — split/utt_ids değerlerini kontrol edin")
    return df.reset_index(drop=True)


def class_weights(labels: Sequence[int]) -> np.ndarray:
    """CrossEntropy için sınıf ağırlıkları: w_c = N / (2 * N_c). Sıra: [spoof, bonafide]."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"Sınıflardan biri boş: {counts}")
    return (len(labels) / (2.0 * counts)).astype(np.float32)


def sample_weights(labels: Sequence[int]) -> np.ndarray:
    """Dengeli örnekleyici için örnek başı ağırlık (her sınıf eşit olasılıkla çekilir)."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    return (1.0 / counts[labels]).astype(np.float64)


# --------------------------------------------------------------------------- #
# torch sınıfları
# --------------------------------------------------------------------------- #
class AudioDataset(Dataset):
    """Ham ses dalgası döndüren ortak Dataset.

    Örnek:
        ds = AudioDataset("data_index/protocols.csv", splits="train", train=True)
        ds_eval = AudioDataset("data_index/protocols.csv", splits="eval")
        ds_itw  = AudioDataset("data_index/protocols.csv", splits="itw")

    transform: numpy dalga formu alıp numpy döndüren fonksiyon (K2'nin augmentation'ı).
               Uzunluk sabitlemeden ÖNCE uygulanır (codec uzunluğu biraz değiştirebilir).
    """

    def __init__(
        self,
        index: str | Path | pd.DataFrame,
        splits: Optional[str | Sequence[str]] = None,
        train: bool = False,
        max_len: int = MAX_LEN,
        utt_ids: Optional[Iterable[str] | str | Path] = None,
        datasets: Optional[str | Sequence[str]] = None,
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        sample_rate: int = SAMPLE_RATE,
    ):
        if torch is None:
            raise ImportError("AudioDataset için torch gerekli")
        self.df = read_index(index, splits=splits, utt_ids=utt_ids, datasets=datasets)
        self.train = train
        self.max_len = max_len
        self.transform = transform
        self.sample_rate = sample_rate
        self._paths = self.df["path"].tolist()
        self._labels = self.df["label"].astype(int).tolist()
        self._attacks = self.df["attack"].astype(str).tolist()
        self._utts = self.df["utt_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.df)

    @property
    def labels(self) -> list[int]:
        return self._labels

    def __getitem__(self, i: int) -> dict:
        wave = load_audio(self._paths[i], self.sample_rate)
        if self.transform is not None:
            wave = self.transform(wave)
        wave = fix_length(wave, self.max_len, random_crop=self.train)
        return {
            "wave": torch.from_numpy(np.ascontiguousarray(wave)),
            "label": self._labels[i],
            "attack": self._attacks[i],
            "utt_id": self._utts[i],
        }

    # --- dengesizlik yardımcıları ---
    def class_weights(self) -> "torch.Tensor":
        return torch.tensor(class_weights(self._labels))

    def balanced_sampler(self, num_samples: Optional[int] = None, seed: int = 0):
        """Her batch'te gerçek/sahte yaklaşık eşit olsun istenirse (shuffle=False ile kullanın)."""
        g = torch.Generator().manual_seed(seed)
        w = torch.as_tensor(sample_weights(self._labels), dtype=torch.double)
        return WeightedRandomSampler(w, num_samples or len(w), replacement=True, generator=g)


class CachedFeatureDataset(Dataset):
    """Önceden hesaplanmış öznitelikleri (src/data/cache_features.py çıktısı) okur.

    Örnek:
        ds = CachedFeatureDataset("cache/logmel", split="train")
        ds[0]["feat"].shape  -> [80, 401]

    Dosyalar: <cache_dir>/<split>_<name>.npy (memmap) + <cache_dir>/<split>_index.csv
    """

    def __init__(self, cache_dir: str | Path, split: str, name: str = "logmel",
                 utt_ids: Optional[Iterable[str] | str | Path] = None):
        if torch is None:
            raise ImportError("CachedFeatureDataset için torch gerekli")
        cache_dir = Path(cache_dir)
        self.feats = np.load(cache_dir / f"{split}_{name}.npy", mmap_mode="r")
        idx = pd.read_csv(cache_dir / f"{split}_index.csv", dtype=ID_DTYPES)
        if len(idx) != len(self.feats):
            raise ValueError(f"İndeks ({len(idx)}) ile öznitelik sayısı ({len(self.feats)}) uyuşmuyor")
        idx["_row"] = np.arange(len(idx))
        if utt_ids is not None:
            idx = read_index(idx, utt_ids=utt_ids)
        self.df = idx
        self._rows = idx["_row"].to_numpy()
        self._labels = idx["label"].astype(int).tolist()
        self._attacks = idx["attack"].astype(str).tolist()
        self._utts = idx["utt_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def labels(self) -> list[int]:
        return self._labels

    def __getitem__(self, i: int) -> dict:
        feat = np.asarray(self.feats[self._rows[i]], dtype=np.float32)
        return {
            "feat": torch.from_numpy(feat),
            "label": self._labels[i],
            "attack": self._attacks[i],
            "utt_id": self._utts[i],
        }

    def class_weights(self) -> "torch.Tensor":
        return torch.tensor(class_weights(self._labels))

    def balanced_sampler(self, num_samples: Optional[int] = None, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        w = torch.as_tensor(sample_weights(self._labels), dtype=torch.double)
        return WeightedRandomSampler(w, num_samples or len(w), replacement=True, generator=g)