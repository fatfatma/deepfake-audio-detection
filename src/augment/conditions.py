"""
Bozulma koşulları kaydı ve rastgele augmentation.  (Sahibi: K2)

Koşul adları (sonuç CSV'sindeki `condition` kolonu bunlardır):
    clean, mp3_16, mp3_32, opus_12, gsm (ya da g711), noise_20, noise_10, noise_5

noise_X: her ses için beyaz ya da pembe gürültü (yazı-tura), X dB SNR.

İki kullanım:
    1) Test seti:  get_conditions()[ad](wave, rng) -> (bozuk_dalga, ayrıntı_metni)
    2) Eğitim:     RandomAugment(seed)  -> AudioDataset(transform=...) olarak da takılır
"""
from __future__ import annotations

import zlib
from typing import Callable, Optional

import numpy as np

from . import codec, noise

Applier = Callable[[np.ndarray, np.random.Generator], "tuple[np.ndarray, str]"]

# Rastgele augmentation (eğitim) parametre aralıkları
P_CODEC = 0.5                    # %50 codec, %50 gürültü
MP3_KBPS = (16, 24, 32)
OPUS_KBPS = (8, 12, 16)
SNR_RANGE_DB = (5.0, 20.0)       # sürekli aralık; test koşulları 20/10/5 bunun içinde


def rng_for(key: str, seed: int = 42) -> np.random.Generator:
    """utt_id + seed'den, makineden bağımsız (hash() değil crc32) deterministik üreteç."""
    return np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])


def get_conditions(phone_backend: str = "auto") -> "dict[str, Applier]":
    """Sıralı koşul sözlüğü. Telefon koşulunun adı backend'e göre 'gsm' ya da 'g711' olur."""
    phone = codec.telephone_backend() if phone_backend == "auto" else phone_backend

    def noisy(snr: float) -> Applier:
        def f(w, rng):
            kind = "white" if rng.random() < 0.5 else "pink"
            return noise.add_noise(w, snr, kind, rng), f"{kind}@{snr:g}dB"
        return f

    return {
        "clean":    lambda w, rng: (w.astype(np.float32, copy=False), "clean"),
        "mp3_16":   lambda w, rng: (codec.mp3(w, 16), "mp3@16k"),
        "mp3_32":   lambda w, rng: (codec.mp3(w, 32), "mp3@32k"),
        "opus_12":  lambda w, rng: (codec.opus(w, 12), "opus@12k"),
        phone:      lambda w, rng: (codec.telephone(w, phone), phone),
        "noise_20": noisy(20),
        "noise_10": noisy(10),
        "noise_5":  noisy(5),
    }


class RandomAugment:
    """Eğitim augmentation'ı: %50 codec / %50 gürültü, parametreler rastgele.

    wave -> wave çağrılabilir olduğundan AudioDataset(transform=RandomAugment(seed)) ile
    anlık da kullanılabilir (K3, CNN için). Önceden üretim için `apply(wave, rng)` kullanılır;
    o da hangi bozulmanın uygulandığını metin olarak döndürür.
    """

    def __init__(self, seed: int = 42, phone_backend: str = "auto"):
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._wkey = None            # (worker_id, torch_seed) -> o worker için üreteç
        self._wrng = None
        self._phone = codec.telephone_backend() if phone_backend == "auto" else phone_backend

    def apply(self, wave: np.ndarray, rng: Optional[np.random.Generator] = None):
        rng = rng if rng is not None else self._rng
        if rng.random() < P_CODEC:
            kind = rng.choice(["mp3", "opus", "phone"])
            if kind == "mp3":
                k = int(rng.choice(MP3_KBPS))
                return codec.mp3(wave, k), f"mp3@{k}k"
            if kind == "opus":
                k = int(rng.choice(OPUS_KBPS))
                return codec.opus(wave, k), f"opus@{k}k"
            return codec.telephone(wave, self._phone), self._phone
        nk = "white" if rng.random() < 0.5 else "pink"
        snr = float(rng.uniform(*SNR_RANGE_DB))
        return noise.add_noise(wave, snr, nk, rng), f"{nk}@{snr:.1f}dB"

    @staticmethod
    def _worker_info():
        """(worker_id, torch_initial_seed) ya da DataLoader worker'ı değilse None."""
        try:
            import torch
            from torch.utils.data import get_worker_info
        except ImportError:
            return None
        info = get_worker_info()
        return None if info is None else (info.id, torch.initial_seed())

    def _current_rng(self) -> np.random.Generator:
        """DataLoader(num_workers>1) altında her worker (ve her epoch) kendi üretecini kullanır.

        Ortak self._rng worker'lara kopyalanırsa hepsi AYNI bozulma dizisini üretirdi.
        """
        info = self._worker_info()
        if info is None:
            return self._rng
        if info != self._wkey:
            self._wkey = info
            self._wrng = np.random.default_rng([self._seed, info[0], info[1] % 2**32])
        return self._wrng

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        return self.apply(wave, self._current_rng())[0]
