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
| K3 | CNN hattı + ortak eğitim döngüsü | `src/features/`, `src/models/resnet.py`, `src/train.py`, `scripts/cache_aug_logmel.py` |
| K4 | Self-supervised Transformer'lar (Wav2Vec 2.0, HuBERT, WavLM) | `src/models/ssl_head.py`, `scripts/extract_embeddings.py`, `scripts/eval_ssl.py`, `scripts/plot_layer_weights.py` |
| K5 | Değerlendirme, Grad-CAM, makale editörlüğü | `src/evaluate.py`, `src/metrics.py`, `src/gradcam.py`, `tests/test_eval.py`, `report/` |
| (toplantıda netleşecek) | AST | `src/models/ast.py` |

## Repo yapısı

```
configs/            deney config'leri (her deney = bir yaml)
                    cnn.yaml, cnn_aug.yaml, ssl_<model>_<clean|aug>.yaml, eval_subset_10k.txt
src/data/           protocols.py, dataset.py, cache_features.py
src/features/       logmel.py
src/augment/        codec.py, noise.py, conditions.py, index.py
src/models/         resnet.py, ssl_head.py
src/train.py        ortak eğitim döngüsü (CNN ve SSL başlıkları)
notebooks/          kaggle_runner.ipynb
scripts/            check_data.py, check_ffmpeg.py, make_eval_subset.py, make_degraded_sets.py,
                    make_augmented_train.py, validate_degraded.py, cache_aug_logmel.py,
                    extract_embeddings.py, eval_ssl.py, plot_layer_weights.py
results/            SADECE csv ve png
tests/              test_data.py, test_augment.py, test_ssl.py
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
6. **SSL embedding'leri:** dondurulmuş model, 13 katmanın zaman ortalaması → `[13, 768]`, float16.
   Normalizasyon: wav2vec2 ve hubert `True`, wavlm `False` (HF preprocessor_config).
7. **Bozulma koşulları:** `clean, mp3_16, mp3_32, opus_12, gsm, noise_20, noise_10, noise_5`
   (eval alt kümesi: `configs/eval_subset_10k.txt`, 2000 bonafide + 8000 spoof, seed=42).
8. **Sonuç CSV'si:** `src/evaluate.py` üretir, her deney için `results/<exp_id>_seed<N>.csv`.
   Kolonlar: `exp_id, model, train_data, seed, set, condition, attack, n, n_bonafide, n_spoof,
   eer_pct, auc, f1_macro, delta_eer, threshold, ckpt, date`.
   `model` ∈ cnn, wav2vec2, hubert, wavlm; `train_data` ∈ clean, aug; `set` ∈ dev, eval, itw, deg_<koşul>.
   `attack = all` setin tamamı, `A07..A19` saldırı bazında EER (tüm bonafide + o saldırı).
   `delta_eer = EER(koşul) − EER(deg_clean)`. F1 eşiği dev setindeki EER noktasından alınır.
   Metrikler tek yerde: `src/metrics.py` (`train.py` de bunu kullanır).

## Veri setleri (Kaggle)

Notebook'unuza *Add Input* ile ekleyin.

| Dataset | İçerik | Kim |
|---|---|---|
| [ASVspoof 2019](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset) | Ham veri (LA kullanılıyor) | — |
| [In The Wild](https://www.kaggle.com/datasets/abdallamohamed312/in-the-wild-audio-deepfake) | Gerçek dünya test seti | — |
| [dfad-logmel](https://www.kaggle.com/datasets/ftmyldz03/dfad-logmel) | Log-Mel önbelleği: train/dev/eval/itw, [80, 401], float16 | K1 |
| [ASVspoof 2019 LA Degraded Eval 10k](https://www.kaggle.com/datasets/dilanelifbaboa/asvspoof2019-la-degraded-eval-10k) | 10k eval × 8 bozulma koşulu | K2 |
| [asvspoof2019-la-train-aug](https://www.kaggle.com/datasets/dilanelifbaboa/asvspoof2019-la-train-aug) | Augmented train (25.380 ses) | K2 |
| [ssl-embeddings-hubert](https://www.kaggle.com/datasets/ftmyldz03/ssl-embeddings-hubert) | HuBERT embedding'leri: train/dev/eval/itw/train_aug + 8 deg seti, [13, 768], float16 | K1 (K4 için) |

Kaggle dataset'leri `/kaggle/input/datasets/<kullanıcı>/<dataset>/` altına bağlar.
Bir dosyanın tam yolunu bulmak için: `!find /kaggle/input -name "train_logmel.npy"`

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
train_feat = CachedFeatureDataset("/kaggle/input/datasets/ftmyldz03/dfad-logmel/cache/logmel", split="train")

# SSL embedding'leri (K4)
hub = CachedFeatureDataset("/kaggle/input/datasets/ftmyldz03/ssl-embeddings-hubert/ssl",
                           split="train", name="hubert")

# Bozuk test seti (tek koşul) ve augmented train (ham ses)
mp3 = degraded_dataset("mp3_16")
tr_aug = augmented_train_dataset()
```

Eğitim:
```bash
python -m src.train --config configs/cnn.yaml --seed 1
python -m src.train --config configs/ssl_hubert_clean.yaml --seed 1
```
Config'lerdeki `cache_dir` yollarını yukarıdaki tam yollarla doldurun.

Değerlendirme (K5, CNN ve SSL için aynı komut):
```bash
# CNN: dev/eval/itw Log-Mel önbelleğinden, 8 bozulma koşulu K2'nin setinden (Log-Mel anlık)
python -m src.evaluate --ckpt checkpoints/cnn_clean_seed1.pt \
    --feat-dir /kaggle/input/datasets/ftmyldz03/dfad-logmel/cache/logmel --scores-dir /kaggle/working/scores
# SSL: hepsi embedding dataset'inden
python -m src.evaluate --ckpt checkpoints/hubert_aug_seed1.pt \
    --feat-dir /kaggle/input/datasets/ftmyldz03/ssl-embeddings-hubert/ssl --scores-dir /kaggle/working/scores
```
Hızlı deneme için `--limit 500`. Çıktı `results/<exp_id>_seed<N>.csv`; bu dosyayı PR ile ekleyin.

Tablolar ve grafikler (makale için, LaTeX dahil) ve CNN Grad-CAM:
```bash
python scripts/make_tables.py --out-dir results --lang en      # results/*.csv -> results/tables, results/figures
python -m src.gradcam --ckpt checkpoints/cnn_clean_seed1.pt --feat-dir <logmel> --layer layer3
```
Hepsini Kaggle'da tek seferde yapmak için: `notebooks/k5_evaluation.ipynb` (Run All).
Makale kaynağı: `report/paper/` (Overleaf'e zip olarak yüklenir).

## Kurulum

### Kaggle (önerilen)
1. Kaggle hesabı açın ve **telefon doğrulaması** yapın. Doğrulama olmadan GPU ve internet açılmıyor.
2. `notebooks/kaggle_runner.ipynb` dosyasını Kaggle'a yükleyin (*File → Import Notebook*).
3. Ayarlar:
   - *Add Input:* yukarıdaki veri setleri
   - *Settings → Accelerator:* GPU T4 (eğitim ve embedding çıkarımı için)
   - *Settings → Internet:* On
4. Uzun işleri **Save Version → Save & Run All** ile çalıştırın.
   GPU gerekiyorsa *Advanced Settings → Run with GPU for this session* seçin.
5. Bitince **Create → New Dataset** ile notebook çıktısından dataset oluşturup ekiple paylaşın.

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
py tests\test_ssl.py
py tests\test_eval.py
```

## Git akışı

- `main` korumalı: her değişiklik **PR** ile girer ve en az 1 kişi onaylar.
- Yeni işe başlarken: `git checkout main` → `git pull` → `git checkout -b k3-cnn` (kendi branch'iniz).
- Branch adı: `k1-...`, `k2-...`, `k3-...`, `k4-...`, `k5-...` gibi.
- Repoya **asla** veri, checkpoint, `.npy` ya da token eklemeyin (`.gitignore` bunları engelliyor).
- Görevler GitHub Issues'ta, durum takibi GitHub Projects tahtasında.
