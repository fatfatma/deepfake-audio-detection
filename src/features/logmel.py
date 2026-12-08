"""
Log-Mel spektrogram.  (Sahibi: K3 — K1 önbellek çıkarırken bunu kullanır)

ORTAK AYARLAR (değişirse önbellek yeniden çıkarılmalı, o yüzden ekibe haber verin):
    sample_rate = 16000, n_fft = 512, win_length = 400 (25 ms), hop_length = 160 (10 ms),
    n_mels = 80, log(x + 1e-6)
    4 sn (64000 örnek) giriş -> çıktı [80, 401]
"""
from __future__ import annotations

import torch
import torchaudio

LOGMEL_CFG = dict(sample_rate=16_000, n_fft=512, win_length=400, hop_length=160, n_mels=80)
EPS = 1e-6


class LogMel(torch.nn.Module):
    def __init__(self, **overrides):
        super().__init__()
        cfg = {**LOGMEL_CFG, **overrides}
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg["sample_rate"],
            n_fft=cfg["n_fft"],
            win_length=cfg["win_length"],
            hop_length=cfg["hop_length"],
            n_mels=cfg["n_mels"],
            power=2.0,
        )

    @torch.no_grad()
    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """wave: [B, T] veya [T]  ->  [B, n_mels, frames] veya [n_mels, frames]"""
        return torch.log(self.mel(wave) + EPS)


def get_feature_fn(name: str) -> torch.nn.Module:
    if name == "logmel":
        return LogMel()
    raise ValueError(f"Bilinmeyen öznitelik: {name}")
