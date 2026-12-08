"""
Gürültü bozulmaları.  (Sahibi: K2)

SNR, SİNYAL GÜCÜNE göre ayarlanır:  SNR = 10 log10(P_sinyal / P_gürültü).
Sabit genlikli gürültü eklenirse sessiz kayıtlar fazla, yüksek sesli kayıtlar az
bozulur; bu yüzden gürültü her ses için o sesin gücüne göre ölçeklenir.

Girdi/çıktı: float32 mono dalga formu (genlik ~[-1, 1]), uzunluk korunur.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

_EPS = 1e-12


def white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f güç spektrumlu gürültü (genlik spektrumu 1/sqrt(f)); FFT ile süzülmüş beyaz gürültü."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    scale = np.zeros_like(f)
    scale[1:] = 1.0 / np.sqrt(f[1:])        # DC bileşeni sıfır
    return np.fft.irfft(spec * scale, n)


_GENERATORS = {"white": white_noise, "pink": pink_noise}


def signal_power(x: np.ndarray) -> float:
    return float(np.mean(np.square(x, dtype=np.float64)))


def add_noise(
    wave: np.ndarray,
    snr_db: float,
    kind: str = "white",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """wave'e `kind` ('white' | 'pink') gürültüyü hedef SNR'da ekler."""
    if kind not in _GENERATORS:
        raise ValueError(f"kind 'white' ya da 'pink' olmalı, gelen: {kind!r}")
    rng = rng if rng is not None else np.random.default_rng()
    wave = np.asarray(wave, dtype=np.float64)

    p_sig = signal_power(wave)
    if p_sig < _EPS:                          # tam sessiz kayıt: oransal gürültü tanımsız
        return wave.astype(np.float32)

    noise = _GENERATORS[kind](len(wave), rng)
    noise = noise / np.sqrt(signal_power(noise) + _EPS)           # birim güç
    noise *= np.sqrt(p_sig / (10.0 ** (snr_db / 10.0)))           # hedef güce ölçekle
    return (wave + noise).astype(np.float32)


def measure_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Doğrulama için: gerçekleşen SNR (dB)."""
    clean = np.asarray(clean, dtype=np.float64)
    resid = np.asarray(noisy, dtype=np.float64) - clean
    return 10.0 * np.log10(signal_power(clean) / (signal_power(resid) + _EPS))
