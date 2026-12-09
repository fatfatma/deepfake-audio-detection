"""
Codec bozulmaları: sesi kodlayıp tekrar çözer.  (Sahibi: K2)

Tüm fonksiyonlar aynı sözleşmeyi izler:
    girdi : float32 mono dalga formu, 16 kHz, genlik ~[-1, 1]
    çıktı : float32 mono dalga formu, 16 kHz, girdiyle AYNI uzunlukta

MP3'ün sabit gecikmesi (MP3_DELAY) atılır; `_match_length` uzunluğu sona sıfır ekleyerek / keserek eşitler.

Koşullar (proje planı):
    mp3_16, mp3_32  -> libmp3lame, 16 / 32 kbps
    opus_12         -> libopus, 12 kbps, VoIP modu (WhatsApp sesli mesajı)
    gsm             -> 8 kHz'e indir + libgsm + 16 kHz'e çık   (telefon hattı)
    g711            -> libgsm yoksa YEDEK: 8 kHz + 300-3400 Hz band-pass + mu-law

ffmpeg sistemde kurulu olmalıdır (Kaggle'da hazır). Veri ffmpeg'e disk yerine
pipe ile verilir; geçici dosya oluşmaz, çok işlemli çalışmada çakışma olmaz.
"""
from __future__ import annotations

import functools
import shutil
import subprocess

import numpy as np

SR = 16_000

# MP3 gecikmesi: LAME encoder gecikmesi (576) + decoder gecikmesi (529) = 1105 örnek (~69 ms).
# Normalde ffmpeg bunu dosyadaki Xing/LAME başlığından okuyup atar; pipe'ta başlık yazılamadığı
# için çıktının başına sessizlik eklenir. ASVspoof'ta baştaki sessizlik süresi bilinen bir
# kısayol (shortcut) olduğundan, codec etkisini sessizlik etkisiyle karıştırmamak için atılır.
# (Opus'ta ffmpeg pre-skip'i kendisi uygular, GSM'de gecikme yok: ölçüm ±14 örnek içinde.)
MP3_DELAY = 1105


# --------------------------------------------------------------------------- #
# ffmpeg yardımcıları
# --------------------------------------------------------------------------- #
def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("ffmpeg bulunamadı (Kaggle'da hazır; yerelde kurup PATH'e ekleyin)")
    return path


@functools.lru_cache(maxsize=None)
def has_encoder(name: str) -> bool:
    """`ffmpeg -encoders` çıktısında verilen kodlayıcı (örn. libgsm) var mı?"""
    try:
        out = subprocess.run(
            [ffmpeg_path(), "-hide_banner", "-encoders"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (RuntimeError, subprocess.CalledProcessError):
        return False
    return any(line.split()[1:2] == [name] for line in out.splitlines() if line.startswith(" "))


def _pipe(args: list[str], data: bytes) -> bytes:
    proc = subprocess.run(
        [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin", *args],
        input=data, capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg hatası: {proc.stderr.decode(errors='replace')[-500:]}")
    return proc.stdout


def _match_length(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros(n - len(x), dtype=x.dtype)])


def _roundtrip(
    wave: np.ndarray,
    enc_args: list[str],
    container: str,
    dec_in_args: list[str] | None = None,
    skip: int = 0,
) -> np.ndarray:
    """wave -> ffmpeg ile kodla (bellekte) -> ffmpeg ile çöz -> 16 kHz float32."""
    wave = np.ascontiguousarray(wave, dtype="<f4")
    blob = _pipe(
        ["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
         *enc_args, "-f", container, "pipe:1"],
        wave.tobytes(),
    )
    raw = _pipe(
        [*(dec_in_args or []), "-f", container, "-i", "pipe:0",
         "-ar", str(SR), "-ac", "1", "-f", "f32le", "pipe:1"],
        blob,
    )
    out = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    return _match_length(out[skip:], len(wave))


# --------------------------------------------------------------------------- #
# Codec fonksiyonları
# --------------------------------------------------------------------------- #
def mp3(wave: np.ndarray, bitrate_kbps: int = 16) -> np.ndarray:
    return _roundtrip(wave, ["-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k"], "mp3", skip=MP3_DELAY)


def opus(wave: np.ndarray, bitrate_kbps: int = 12) -> np.ndarray:
    return _roundtrip(
        wave,
        ["-c:a", "libopus", "-b:a", f"{bitrate_kbps}k", "-application", "voip"],
        "ogg",
    )


def gsm(wave: np.ndarray) -> np.ndarray:
    """GSM 06.10: 8 kHz mono'ya indir, libgsm ile sıkıştır, 16 kHz'e geri çıkar."""
    return _roundtrip(
        wave,
        ["-ar", "8000", "-ac", "1", "-c:a", "libgsm"],
        "gsm",
        dec_in_args=["-ar", "8000"],   # ham .gsm akışında örnekleme hızı başlıkta yok
    )


def g711(wave: np.ndarray) -> np.ndarray:
    """YEDEK telefon hattı: 8 kHz + 300-3400 Hz band-pass + mu-law (G.711), saf numpy/scipy."""
    from scipy.signal import butter, resample_poly, sosfilt

    x = resample_poly(np.asarray(wave, dtype=np.float64), 1, 2)          # 16k -> 8k (anti-alias dahil)
    sos = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")
    x = np.clip(sosfilt(sos, x), -1.0, 1.0)

    mu = 255.0
    comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)          # sıkıştır
    q = np.round((comp + 1.0) / 2.0 * 255.0) / 255.0 * 2.0 - 1.0         # 8 bit nicemle
    x = np.sign(q) * ((1.0 + mu) ** np.abs(q) - 1.0) / mu                # aç

    y = resample_poly(x, 2, 1).astype(np.float32)                         # 8k -> 16k
    return _match_length(y, len(wave))


def telephone_backend() -> str:
    """'gsm' (libgsm varsa) ya da 'g711' (yedek). Koşul adı ve CSV'ler buna göre adlanır."""
    return "gsm" if has_encoder("libgsm") else "g711"


def telephone(wave: np.ndarray, backend: str = "auto") -> np.ndarray:
    if backend == "auto":
        backend = telephone_backend()
    if backend == "gsm":
        return gsm(wave)
    if backend == "g711":
        return g711(wave)
    raise ValueError(f"bilinmeyen telefon backend'i: {backend}")
