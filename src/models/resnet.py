"""
Log-Mel üzerinde çalışan ResNet18 sınıflandırıcı.  (Sahibi: K3)

Giriş : [B, 80, 401] ya da [B, 1, 80, 401]  (Log-Mel, bkz. src/features/logmel.py)
Çıkış : [B, 2] logit. Sıra veri sözleşmesiyle aynı: 0 = spoof, 1 = bonafide.
Skor  : logit[:, 1] - logit[:, 0]  -> yüksek skor "gerçek" demek (bkz. score()).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


NORMS = ("none", "gmn", "cmn", "cmvn")


class ResNet18Spoof(nn.Module):
    def __init__(self, pretrained: bool = True, num_classes: int = 2, dropout: float = 0.0,
                 cmn: bool = False, norm: str | None = None):
        super().__init__()
        # Girdi normalizasyonu (parametresiz; kapalıyken davranış eskisi gibi):
        #   "cmn"  : her Mel bandından sesin kendi zaman ortalaması çıkarılır (kanal/kayıt ortamı
        #            kaynaklı sabit spektral farkları siler). cmn=True ile aynı şey.
        #   "gmn"  : sesin tüm Log-Mel'inin tek bir genel ortalaması çıkarılır (yalnız seviye).
        #   "cmvn" : "cmn" + her banttaki zaman standart sapmasına bölme.
        if norm is None:
            norm = "cmn" if cmn else "none"
        if norm not in NORMS:
            raise ValueError(f"norm {NORMS} içinden biri olmalı, verilen: {norm!r}")
        self.norm = norm
        self.cmn = norm == "cmn"
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)

        # 1) İlk konvolüsyonu tek kanala çevir. ImageNet ağırlığı varsa
        #    3 kanalın ortalaması tek kanala aktarılır.
        old = net.conv1
        conv1 = nn.Conv2d(
            1, old.out_channels,
            kernel_size=old.kernel_size, stride=old.stride, padding=old.padding, bias=False,
        )
        if pretrained:
            with torch.no_grad():
                conv1.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        net.conv1 = conv1

        # 2) Son katmanı 2 sınıfa indir.
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.fc.in_features, num_classes))

        # Log-Mel değerleri (yaklaşık -14 ... +10) ImageNet piksel aralığına benzemiyor.
        # Öğrenilebilir istatistikli bir BatchNorm girişi ölçekler.
        self.input_norm = nn.BatchNorm2d(1)
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:          # [B, 80, 401] -> [B, 1, 80, 401]
            x = x.unsqueeze(1)
        if self.norm == "gmn":    # [B, 1, 80, T]: tek bir genel ortalama (yalnız seviye)
            x = x - x.mean(dim=(-2, -1), keepdim=True)
        elif self.norm in ("cmn", "cmvn"):   # her bant için zaman ekseninde ortalama çıkar
            x = x - x.mean(dim=-1, keepdim=True)
            if self.norm == "cmvn":          # ... ve zaman standart sapmasına böl
                x = x / (x.std(dim=-1, keepdim=True) + 1e-5)
        return self.net(self.input_norm(x))


@torch.no_grad()
def score(logits: torch.Tensor) -> torch.Tensor:
    """Gerçek (bonafide=1) lehine skor. EER ve ROC bunu kullanır."""
    return logits[:, 1] - logits[:, 0]


def build_resnet18(pretrained: bool = True, **kwargs) -> ResNet18Spoof:
    return ResNet18Spoof(pretrained=pretrained, **kwargs)
