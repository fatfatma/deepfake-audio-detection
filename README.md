# Gerçek Dünya Bozulmalarına Dayanıklı Sahte Ses Tespiti

CENG418 Derin Öğrenme dönem projesi. Ana soru: Derin öğrenme tabanlı sahte ses
dedektörleri, eğitimde hiç görmedikleri TTS/VC yöntemlerine, codec sıkıştırmasına
(MP3/Opus/GSM) ve gürültüye karşı ne kadar dayanıklı?

- **Modeller:**
  - 2D CNN: Log-Mel + ResNet18
  - Self-supervised Transformer'lar (dondurulmuş + MLP başlık): Wav2Vec 2.0, HuBERT, WavLM
  - Spektrogram Transformer'ı: AST (Audio Spectrogram Transformer)
- **Veri:** ASVspoof 2019 LA (train/dev: A01–A06, eval: A07–A19) ve In-the-Wild
- **Metrikler:** EER, ROC-AUC, Macro F1, ΔEER
- **Teslimler:** Ders raporu ve makale ayrı ayrı

## Ekip ve sorumluluklar

| Kişi | Alan | Klasörler |
|---|---|---|
| K1 | Veri ve altyapı, ders raporu editörlüğü | `src/data/`, `scripts/check_data.py`, `notebooks/` |
| K2 | Bozulma ve augmentation | `src/augment/`, `scripts/make_*.py`, `scripts/validate_degraded.py` |
| K3 | CNN hattı + ortak eğitim döngüsü | `src/features/`, `src/models/resnet.py`, `src/train.py` |
| K4 | Self-supervised Transformer'lar (Wav2Vec 2.0, HuBERT, WavLM) | `src/models/ssl_head.py`, embedding script'i |
| K5 | Değerlendirme, Grad-CAM, makale editörlüğü | `src/evaluate.py`, `src/metrics.py`, `src/gradcam.py`, `report/` |
| (toplantıda netleşecek) | AST | `src/models/ast.py` |

## Repo yapısı

```
configs/            deney config'leri (her deney = bir yaml), eval_subset_10k.txt
src/data/           protocols.py, dataset.py, cache_features.py
src/features/       logmel.py
src/augment/        codec.py, noise.py, conditions.py, index.py
src/models/         resnet.py, ssl_head.py, ast.py
src/train.py        ortak eğitim döngüsü
src/evaluate.py     tüm test setlerinde değerlendirme -> results/*.csv
notebooks/          kaggle_runner.ipynb
scripts/            check_data.py, check_ffmpeg.py, make_eval_subset.py,
                    make_degraded_sets.py, make_augmented_train.py, validate_degraded.py
results/            SADECE csv ve png
tests/              test_data.py, test_augment.py
```

## Ortak sözleşme (tek başına değiştirmeyin; değişecekse ekibe sorun)

1. **Etiketler:** `1 = bonafide (gerçek)`, `0 = spoof (sahte)`. Skor yüksekse "gerçek" demek.
2. **Ses:** 16 kHz, mono, 4 sn (64.000 örnek). Kısa sesler tekrarlanarak doldurulur.
   Eğitimde rastgele pencere, değerlendirmede baştan kırpma kullanılır.
3. **Dataset çıktısı:** `{"wave": [T], "label": int, "attack": str, "utt_id": str}`
   (önbellekli sürümde `wave` yerine `feat` gelir).
4. **İndeks (`protocols.csv`) kolonları:** `utt_id, path, label, attack, split, speaker, dataset`
   (`split` ∈ train, dev, eval, itw). `utt_id` her zaman string okunur.
5. **Log-Mel:** n_fft=512, win=400, hop=160, n_mels=80, log(x+1e-6) → çıktı `[80, 401]`.
6. **Bozulma koşulları:** `clean, mp3_16, mp3_32, opus_12, gsm, noise_20, noise_10, noise_5`
   (eval alt kümesi: `configs/eval_subset_10k.txt`, 2000 bonafide + 8000 spoof, seed=42).
7. **Sonuç CSV'si:** formatı K5 belirler, `src/evaluate.py` içinde tanımlanır.

## Veri setleri (Kaggle)

Notebook'unuza *Add Input* ile ekleyin. Private olanlar için erişim isteyin.

| Dataset | İçerik | Kim |
|---|---|---|
| [ASVspoof 2019](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset) | Ham veri (LA kullanılıyor) | — |
| [In The Wild](https://www.kaggle.com/datasets/abdallamohamed312/in-the-wild-audio-deepfake) | Gerçek dünya test seti | — |
| [dfad-logmel](https://www.kaggle.com/datasets/dilanelifbaboa/asvspoof2019-la-train-aug ) | Log-Mel önbelleği, 4 split, [80, 401], float16 | K1 |
| [ASVspoof 2019 LA Degraded Eval 10k](https://www.kaggle.com/datasets/dilanelifbaboa/asvspoof2019-la-degraded-eval-10k) | 10k eval × 8 bozulma koşulu | K2 |
| [asvspoof2019-la-train-aug](https://www.kaggle.com/datasets/dilanelifbaboa/asvspoof2019-la-train-aug) | Augmented train (25.380 ses) | K2 |

## Kullanım

```python
import torch
from src.data.dataset import AudioDataset, CachedFeatureDataset
from src.augment.index import degraded_dataset, augmented_train_dataset

# Ham ses
train = AudioDataset("data_index/protocols.csv", splits="train", train=True)
dev   = AudioDataset("data_index/protocols.csv", splits="dev")
itw   = AudioDataset("data_index/protocols.csv", splits="itw")

# Dengesizlik (train'de ~1 gerçek : 9 sahte)
loss_fn = torch.nn.CrossEntropyLoss(weight=train.class_weights())
# veya: DataLoader(train, sampler=train.balanced_sampler(), batch_size=64)

# Önbellekli Log-Mel (CNN için çok daha hızlı)
train_feat = CachedFeatureDataset("/kaggle/input/dfad-logmel/cache/logmel", split="train")

# Bozuk test seti (tek koşul) ve augmented train
mp3 = degraded_dataset("mp3_16")
tr_aug = augmented_train_dataset()
```

Önbellek yolu dataset'i eklediğiniz ada göre değişebilir; emin değilseniz `!ls /kaggle/input` ile bakın.

## Kurulum

### Kaggle (önerilen)
1. Kaggle hesabı açın ve **telefon doğrulaması** yapın. Doğrulama olmadan GPU ve internet açılmıyor.
2. `notebooks/kaggle_runner.ipynb` dosyasını Kaggle'a yükleyin (*File → Import Notebook*).
3. Ayarlar:
   - *Add Input:* yukarıdaki veri setleri
   - *Settings → Accelerator:* GPU T4 (eğitim için)
   - *Settings → Internet:* On
4. Uzun işleri **Save Version → Save & Run All** ile çalıştırın. Çıktıyı *New Dataset* yapıp ekiple paylaşın.

### Yerel (Windows, cmd)
```bat
git clone https://github.com/fatfatma/deepfake-audio-detection.git
cd deepfake-audio-detection
py -m venv .venv
.venv\Scripts\activate
:: önce pytorch.org'daki CUDA'lı torch kurulum komutunu çalıştırın, sonra:
pip install -r requirements.txt
py tests\test_data.py
py tests\test_augment.py
```

## Git akışı

- `main` korumalı: her değişiklik **PR** ile girer ve en az 1 kişi onaylar.
- Yeni işe başlarken: `git checkout main` → `git pull` → `git checkout -b k3-cnn` (kendi branch'iniz).
- Branch adı: `k1-...`, `k2-...`, `k3-cnn`, `k4-ssl`, `k5-eval` gibi.
- Repoya **asla** veri, checkpoint, `.npy` ya da token eklemeyin (`.gitignore` bunları engelliyor).
- Görevler GitHub Issues'ta, durum takibi GitHub Projects tahtasında.
