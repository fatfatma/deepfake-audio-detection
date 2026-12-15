"""
Ortak metrikler.  (Sahibi: K5)

Bütün modeller (CNN, SSL başlıkları) bu dosyadaki fonksiyonlarla ölçülür:
src/train.py dev EER'ini, src/evaluate.py test sonuçlarını buradan hesaplar.

Sözleşme:
    labels : 1 = bonafide (gerçek), 0 = spoof (sahte)
    scores : yüksek skor = "gerçek"  (skor = logit[1] - logit[0])

Metrikler:
    EER       : yanlış kabul (spoof'u gerçek sanma, FAR) ile yanlış red (gerçeği reddetme, FRR)
                oranlarının eşit olduğu nokta. ROC eğrisinde FAR ve FRR'nin kesiştiği iki
                komşu nokta arasında doğrusal ara değer alınır.
    ROC-AUC   : sklearn.roc_auc_score
    Macro F1  : eşik DEV setindeki EER noktasından alınır, test setlerinde aynı eşik kullanılır
                (test setinde eşik seçmek sonuçları iyimser gösterir).
    ΔEER      : EER(bozuk koşul) - EER(temiz koşul), yüzde puanı.

Saldırı bazında EER: tüm bonafide sesler + yalnızca o saldırının sahte sesleri.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def _check(labels, scores):
    labels = np.asarray(labels).astype(int).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if labels.shape != scores.shape:
        raise ValueError(f"labels {labels.shape} ve scores {scores.shape} aynı uzunlukta olmalı")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels yalnızca 0 (spoof) ve 1 (bonafide) içermeli")
    if labels.min() == labels.max():
        raise ValueError("EER/AUC için iki sınıf da gerekli (setteki herkes aynı etikette)")
    if not np.isfinite(scores).all():
        raise ValueError("scores içinde NaN/inf var")
    return labels, scores


def eer_and_threshold(labels, scores) -> tuple[float, float]:
    """(EER, eşik) döndürür. EER 0..1 aralığında; skor >= eşik ise 'gerçek' denir."""
    labels, scores = _check(labels, scores)
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1, drop_intermediate=False)
    fnr = 1.0 - tpr
    diff = fnr - fpr                     # eşik düştükçe fnr azalır, fpr artar -> diff azalan
    i = int(np.argmax(diff <= 0))        # FAR'ın FRR'yi ilk geçtiği/yakaladığı nokta
    if i == 0:
        return float((fpr[0] + fnr[0]) / 2), float(thr[0])
    # i-1 ile i arasında diff işaret değiştiriyor: doğrusal ara değer
    d0, d1 = diff[i - 1], diff[i]
    a = d0 / (d0 - d1) if d0 != d1 else 0.0
    eer = (fpr[i - 1] + a * (fpr[i] - fpr[i - 1]) + fnr[i - 1] + a * (fnr[i] - fnr[i - 1])) / 2
    # eşik: ara değerin yakın olduğu uçtaki gerçek eşik (sonsuz olmayan)
    t = thr[i] if a >= 0.5 or not np.isfinite(thr[i - 1]) else thr[i - 1]
    return float(eer), float(t)


def compute_eer(labels, scores) -> float:
    """EER (0..1). src/train.py bu imzayı bekler."""
    return eer_and_threshold(labels, scores)[0]


def compute_auc(labels, scores) -> float:
    labels, scores = _check(labels, scores)
    return float(roc_auc_score(labels, scores))


def macro_f1(labels, scores, threshold: float) -> float:
    """Verilen eşikte (skor >= eşik -> bonafide) iki sınıfın F1 ortalaması."""
    labels = np.asarray(labels).astype(int).ravel()
    pred = (np.asarray(scores, dtype=np.float64).ravel() >= threshold).astype(int)
    return float(f1_score(labels, pred, average="macro", labels=[0, 1], zero_division=0))


def summarize(labels, scores, threshold: Optional[float] = None) -> dict:
    """Tek bir test seti için {n, n_bonafide, n_spoof, eer_pct, auc, f1_macro}.

    threshold: dev setinden gelen EER eşiği. Verilmezse F1 boş (NaN) bırakılır.
    """
    labels, scores = _check(labels, scores)
    return {
        "n": int(len(labels)),
        "n_bonafide": int(labels.sum()),
        "n_spoof": int(len(labels) - labels.sum()),
        "eer_pct": 100.0 * compute_eer(labels, scores),
        "auc": compute_auc(labels, scores),
        "f1_macro": macro_f1(labels, scores, threshold) if threshold is not None else float("nan"),
    }


def per_attack(labels, scores, attacks: Sequence[str], threshold: Optional[float] = None) -> dict:
    """Saldırı bazında metrikler: {saldırı: summarize(...)}.

    Her saldırı için tüm bonafide sesler + o saldırının sahte sesleri kullanılır.
    """
    labels, scores = _check(labels, scores)
    attacks = np.asarray(attacks).astype(str)
    bona = labels == 1
    out = {}
    for a in sorted(set(attacks[~bona])):
        m = bona | (attacks == a)
        out[a] = summarize(labels[m], scores[m], threshold)
    return out
