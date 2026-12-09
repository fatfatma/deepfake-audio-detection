# Gerçek Dünya Bozulmalarına Dayanıklı Sahte Ses Tespiti

CENG418 Derin Öğrenme dönem projesi. Ana soru: Derin öğrenme tabanlı sahte ses
dedektörleri, eğitimde hiç görmedikleri TTS/VC yöntemlerine, codec sıkıştırmasına
(MP3/Opus/GSM) ve gürültüye karşı ne kadar dayanıklı?

- **Modeller:** Log-Mel + ResNet18 (2D CNN) ve dondurulmuş Wav2Vec 2.0 + MLP
- **Veri:** ASVspoof 2019 LA (train/dev: A01–A06, eval: A07–A19) ve In-the-Wild
- **Metrikler:** EER, ROC-AUC, Macro F1, ΔEER

## Ekip ve sorumluluklar

| Kişi | Alan | Klasörler |
|---|---|---|
| K1 | Veri ve altyapı | `src/data/`, `scripts/`, `notebooks/` |
| K2 | Bozulma ve augmentation | `src/augment/` |
| K3 | CNN hattı + ortak eğitim döngüsü | `src/features/`, `src/models/resnet.py`, `src/train.py` |
| K4 | Wav2Vec 2.0 hattı | `src/models/w2v_head.py`, embedding script'i |
| K5 | Değerlendirme, Grad-CAM, rapor | `src/evaluate.py`, `src/metrics.py`, `src/gradcam.py`, `report/` |

## Repo yapısı

```
configs/            deney config'leri (her deney = bir yaml)
src/data/           protocols.py, dataset.py, cache_features.py
src/features/       logmel.py
src/augment/        codec.py, noise.py
src/models/         resnet.py, w2v_head.py
src/train.py        ortak eğitim döngüsü
src/evaluate.py     tüm test setlerinde değerlendirme -> results/*.csv
notebooks/          kaggle_runner.ipynb
scripts/            check_data.py
results/            SADECE csv ve png
tests/              python tests/test_data.py
```

## Ortak sözleşme (tek başına değiştirmeyin; değişecekse ekibe sorun)

1. **Etiketler:** `1 = bonafide (gerçek)`, `0 = spoof (sahte)`. Skor yüksekse "gerçek" demek.
2. **Ses:** 16 kHz, mono, 4 sn (64.000 örnek). Kısa sesler tekrarlanarak doldurulur.
   Eğitimde rastgele pencere, değerlendirmede baştan kırpma kullanılır.
3. **Dataset çıktısı:** `{"wave": [T], "label": int, "attack": str, "utt_id": str}`
   (önbellekli sürümde `wave` yerine `feat` gelir).
4. **İndeks (`protocols.csv`) kolonları:** `utt_id, path, label, attack, split, speaker, dataset`
   (`split` ∈ train, dev, eval, itw).
5. **Log-Mel:** n_fft=512, win=400, hop=160, n_mels=80, log(x+1e-6) → çıktı `[80, 401]`.
6. **Sonuç CSV'si:** formatı K5 belirler, `src/evaluate.py` içinde tanımlanır.

## Veri setleri (Kaggle)

Notebook'unuza *Add Input* ile ekleyin. Private olanlar için erişim isteyin.

| Dataset | İçerik | Kim |
|---|---|---|
| [ASVspoof 2019](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset) | Ham veri (LA kullanılıyor) | — |
| [In The Wild](https://www.kaggle.com/datasets/abdallamohamed312/in-the-wild-audio-deepfake) | Gerçek dünya test seti | — |
| [dfad-logmel](<LINK>) | Log-Mel önbelleği, 4 split, [80, 401], float16 | K1 |
| [ASVspoof 2019 LA Degraded Eval 10k](<LINK>) | 10k eval × 8 bozulma koşulu | K2 |
| [asvspoof2019-la-train-aug](https://www.kaggle.com/datasets/dilanelifbaboa/asvspoof2019-la-train-aug) | Augmented train (25.380 ses) | K2 |

Yükleme kısayolları:
- `CachedFeatureDataset("/kaggle/input/.../logmel", split="train")`
- `degraded_dataset("mp3_16")` / `augmented_train_dataset()` (`src.augment.index`)

## Kullanım

```python
from src.data.dataset import AudioDataset, CachedFeatureDataset

train = AudioDataset("data_index/protocols.csv", splits="train", train=True)
dev   = AudioDataset("data_index/protocols.csv", splits="dev")
itw   = AudioDataset("data_index/protocols.csv", splits="itw")
subset = AudioDataset("data_index/protocols.csv", splits="eval",
                      utt_ids="configs/eval_subset_10k.txt")   # K2'nin alt kümesi

loss_fn = torch.nn.CrossEntropyLoss(weight=train.class_weights())   # 1:9 dengesizlik için
# veya: DataLoader(train, sampler=train.balanced_sampler(), batch_size=64)

# Önbellekli Log-Mel (CNN eğitimi için çok daha hızlı)
train_feat = CachedFeatureDataset("/kaggle/input/<logmel-dataset>/logmel", split="train")
```

## Kurulum

### Kaggle (önerilen)
1. Kaggle hesabı açın ve **telefon doğrulaması** yapın. Doğrulama olmadan GPU ve internet açılmıyor.
2. `notebooks/kaggle_runner.ipynb` dosyasını Kaggle'a yükleyin (*File → Import Notebook*).
3. Sağ panelden şunları ayarlayın:
   - *Add Input:* veri setlerini ekleyin
   - *Accelerator:* GPU T4
   - *Internet:* On
   - *Secrets:* `GITHUB_TOKEN` adıyla token'ınızı ekleyin (repo private ise)
4. Uzun işleri **Save Version → Save & Run All** ile çalıştırın. Çıktıyı *New Dataset* yapıp ekiple paylaşın.

### Yerel (Windows, cmd)
```bat
git clone https://github.com/<org>/deepfake-audio-detection.git
cd deepfake-audio-detection
py -m venv .venv
.venv\Scripts\activate
:: önce pytorch.org'daki CUDA'lı torch kurulum komutunu çalıştırın, sonra:
pip install -r requirements.txt
py tests\test_data.py
py -m src.data.protocols --asvspoof-root D:\data\ASVspoof2019 --itw-root D:\data\release_in_the_wild
py scripts\check_data.py
```

## Git akışı

- `main` korumalı: doğrudan push yok, her değişiklik **PR** ile girer ve en az 1 kişi onaylar.
- Branch adı: `k1-data`, `k2-augment`, `k3-cnn`, `k4-w2v`, `k5-eval` (gerekirse `k3-cnn-aug` gibi).
- Başlamadan önce `git pull origin main`; PR açmadan önce main'i kendi branch'inize merge edin.
- Repoya **asla** veri, checkpoint, `.npy` ya da token eklemeyin (`.gitignore` bunları engelliyor).
- Görevler GitHub Issues'ta, durum takibi GitHub Projects tahtasında.
