"""ffmpeg codec desteği kontrolü (K2, Gün 1).   python scripts/check_ffmpeg.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.augment import codec


def main() -> int:
    print("ffmpeg:", codec.ffmpeg_path())
    need = {"libmp3lame": "MP3", "libopus": "Opus", "libgsm": "GSM"}
    for enc, name in need.items():
        print(f"  {name:5s} ({enc:10s}): {'VAR' if codec.has_encoder(enc) else 'YOK'}")
    backend = codec.telephone_backend()
    print(f"Telefon koşulu backend'i: {backend}" + ("  (YEDEK G.711 kullanılacak)" if backend == "g711" else ""))

    rng = np.random.default_rng(0)
    x = (0.1 * rng.standard_normal(64000)).astype(np.float32)
    ok = True
    for name, fn in [("mp3_16", lambda w: codec.mp3(w, 16)), ("mp3_32", lambda w: codec.mp3(w, 32)),
                     ("opus_12", lambda w: codec.opus(w, 12)), ("telephone", codec.telephone)]:
        try:
            y = fn(x)
            good = y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
            print(f"  {name:10s}: {'OK' if good else 'HATALI ÇIKTI'}  shape={y.shape}")
            ok &= good
        except Exception as e:  # noqa: BLE001
            print(f"  {name:10s}: HATA -> {e}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
