"""The 38 audio features the model was trained on, copied from the CSCI 6364 project code (src/ssoff/).

Training and serving must compute features the same way, so this file reproduces three pieces of that code
exactly: picking the 3 seconds with the most talking (realtest.load_clip), scaling to a fixed loudness
(synth.scale_to_db) and the feature vector itself (features.extract).
"""
from __future__ import annotations

import librosa
import numpy as np

SAMPLE_RATE = 22_050
CLIP_SECONDS = 3.0
LEVEL_DB = -26.0            # every clip is scaled to this RMS level before features
N_MFCC = 13
N_CONTRAST_BANDS = 7

FEATURE_NAMES = (
    [f"mfcc{i}_mean" for i in range(N_MFCC)]
    + [f"mfcc{i}_var" for i in range(N_MFCC)]
    + ["centroid_mean", "rolloff_mean", "flatness_mean", "zcr_mean"]
    + [f"contrast{i}_mean" for i in range(N_CONTRAST_BANDS)]
    + ["crest_factor"]
)


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.0


def scale_to_db(y: np.ndarray, level_db: float) -> np.ndarray:
    """Scale so the RMS is `level_db` dBFS."""
    r = rms(y)
    return y * (10 ** (level_db / 20) / r) if r > 0 else y


def most_active_window(y: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, float]:
    """The CLIP_SECONDS window with the most talking in it, and where it starts (seconds)."""
    n = int(CLIP_SECONDS * sr)
    if len(y) <= n:
        return (np.pad(y, (0, n - len(y))) if len(y) else np.zeros(n, np.float32)), 0.0
    hop = sr // 50
    frames = np.sqrt(np.mean(y[: len(y) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    active = (frames > 0.1 * max(float(frames.max()), 1e-9)).astype(float)
    scores = np.convolve(active, np.ones(n // hop), mode="valid")
    start = int(np.argmax(scores)) * hop
    return y[start:start + n], start / sr


def crest_factor(y: np.ndarray) -> float:
    """Peak divided by RMS. Clipping flattens the peaks, so this drops."""
    r = rms(y)
    return float(np.max(np.abs(y)) / r) if r > 0 else 0.0


def extract(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Feature vector (length len(FEATURE_NAMES)) for one 3-second clip."""
    y = scale_to_db(np.asarray(y, dtype=np.float32), LEVEL_DB)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    S = np.abs(librosa.stft(y)) ** 2
    contrast = librosa.feature.spectral_contrast(S=librosa.power_to_db(S), sr=sr, n_bands=N_CONTRAST_BANDS - 1)
    vec = np.concatenate([
        mfcc.mean(axis=1), mfcc.var(axis=1),
        [librosa.feature.spectral_centroid(y=y, sr=sr).mean(),
         librosa.feature.spectral_rolloff(y=y, sr=sr).mean(),
         librosa.feature.spectral_flatness(y=y).mean(),
         librosa.feature.zero_crossing_rate(y).mean()],
        contrast.mean(axis=1),
        [crest_factor(y)],
    ])
    assert vec.size == len(FEATURE_NAMES), vec.size
    return vec.astype(np.float32)


def spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE, n_mels: int = 64, max_frames: int = 120) -> dict:
    """A small log-mel spectrogram of the analysed window, for the client to draw (no audio library needed there)."""
    m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels), ref=np.max, top_db=80)
    step = max(1, int(np.ceil(m.shape[1] / max_frames)))
    m = m[:, ::step]
    return {"db": np.round(m, 1).tolist(),
            "hz": np.round(librosa.mel_frequencies(n_mels=n_mels, fmax=sr / 2), 0).tolist(),
            "seconds": np.round(np.arange(m.shape[1]) * step * 512 / sr, 3).tolist()}
