"""
SSL embedding'leri üzerinde çalışan sınıflandırıcı başlığı.  (Sahibi: K4)

Girdi : [B, L, D]  -> L = 13 katman, D = 768 (Wav2Vec 2.0 / HuBERT / WavLM base, zaman ekseninde ortalanmış)
Çıktı : [B, 2]     -> logit, sıra 0 = spoof, 1 = bonafide (K3'ün train.py sözleşmesi)

Akış:
    13 katmanın her biri LayerNorm'dan geçer (katmanların ölçekleri farklı olduğu için)
    -> öğrenilebilir, softmax ile normalize edilmiş katman ağırlıklarıyla ağırlıklı toplam
    -> 768 -> 256 -> 2 MLP (dropout'lu)

layer_weights(): eğitim sonrası "hangi katman kullanılıyor?" grafiği için softmax ağırlıkları.
only_layer=k   : tek katmanlı probe (katman analizi için; ağırlıklı toplam yerine sadece k. katman).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSLHead(nn.Module):
    def __init__(self, num_layers: int = 13, dim: int = 768, hidden: int = 256,
                 dropout: float = 0.3, norm_layers: bool = True, only_layer: int | None = None):
        super().__init__()
        # katman sayısı, boyut ve LayerNorm tercihini sakla
        self.num_layers, self.dim, self.norm_layers = num_layers, dim, norm_layers
        # tek katman modu: None ise tüm katmanlar ağırlıklı toplanır
        if only_layer is not None and not (0 <= only_layer < num_layers):
            raise ValueError(f"only_layer 0..{num_layers - 1} aralığında olmalı, gelen: {only_layer}")
        self.only_layer = only_layer
        # katman ağırlıkları: 0 ile başlar -> softmax sonrası başlangıçta hepsi eşit (1/13)
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        # 768 -> 256 -> 2 sınıflandırıcı
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            # doğrusal olmayan aktivasyon
            nn.ReLU(),
            # aşırı öğrenmeyi azaltır
            nn.Dropout(dropout),
            # 2 sınıf: spoof / bonafide
            nn.Linear(hidden, 2),
        )

    def layer_weights(self) -> torch.Tensor:
        # softmax ile normalize edilmiş katman ağırlıkları (toplamı 1), grafik için
        return F.softmax(self.layer_logits, dim=0).detach().cpu()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fp16 olarak saklanan embedding'i float32'ye çevir
        x = x.float()
        # beklenen şekil [B, L, D] değilse erken ve anlaşılır hata ver
        if x.ndim != 3 or x.shape[1] != self.num_layers or x.shape[2] != self.dim:
            raise ValueError(f"Beklenen [B, {self.num_layers}, {self.dim}], gelen {tuple(x.shape)}")
        # her katmanı kendi içinde normalize et (parametresiz LayerNorm, son eksen üzerinde)
        if self.norm_layers:
            x = F.layer_norm(x, (self.dim,))
        # tek katman modu: sadece seçilen katmanı al
        if self.only_layer is not None:
            pooled = x[:, self.only_layer]
        else:
            # ağırlıkları [1, L, 1] şekline getirip katman ekseninde topla -> [B, D]
            w = F.softmax(self.layer_logits, dim=0).view(1, -1, 1)
            pooled = (x * w).sum(dim=1)
        # MLP ile 2 sınıf logit'i
        return self.mlp(pooled)


def build_ssl_head(**kwargs) -> SSLHead:
    # train.py build_model: cfg["model"]["args"] sözlüğü buraya açılarak gelir
    return SSLHead(**kwargs)
