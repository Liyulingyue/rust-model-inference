"""Official Cohere ASR v2 front-end tables.

The released checkpoint stores ``preprocessor.featurizer.fb`` and
``preprocessor.featurizer.window`` as BF16.  The pinned Transformers feature
extractor ignores those stored copies and rebuilds both tables in F32:

* ``torch.hann_window(win_length, periodic=False)``
* ``transformers.audio_utils.mel_filter_bank(..., norm="slaney",
  mel_scale="slaney", dtype=np.float32)``

This module ports the NumPy filterbank verbatim and computes the symmetric
Hann window in F64 before rounding to F32 (within one ULP of Torch's F32
kernel).  Converting the released checkpoint's BF16 tables back to F32 is not
the same contract.
"""

from __future__ import annotations

import numpy as np


def _hertz_to_mel(freq, mel_scale: str = "slaney"):
    if mel_scale != "slaney":
        raise ValueError(f"unsupported mel scale {mel_scale!r}")
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0
    if isinstance(freq, np.ndarray):
        log_region = freq >= min_log_hertz
        mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    elif freq >= min_log_hertz:
        mels = min_log_mel + np.log(freq / min_log_hertz) * logstep
    return mels


def _mel_to_hertz(mels, mel_scale: str = "slaney"):
    if mel_scale != "slaney":
        raise ValueError(f"unsupported mel scale {mel_scale!r}")
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    if isinstance(mels, np.ndarray):
        log_region = mels >= min_log_mel
        freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    elif mels >= min_log_mel:
        freq = min_log_hertz * np.exp(logstep * (mels - min_log_mel))
    return freq


def _triangular_filter_bank(fft_freqs: np.ndarray, filter_freqs: np.ndarray) -> np.ndarray:
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    return np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes))


def mel_filter_bank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
    dtype=np.float32,
) -> np.ndarray:
    """Slaney-normalized filterbank, matching Transformers' implementation."""
    mel_min = _hertz_to_mel(min_frequency)
    mel_max = _hertz_to_mel(max_frequency)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hertz(mel_freqs)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)
    mel_filters = _triangular_filter_bank(fft_freqs, filter_freqs).astype(dtype, copy=False)
    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    mel_filters *= np.expand_dims(enorm, 0)
    return mel_filters


def hann_window(window_length: int) -> np.ndarray:
    """Symmetric Hann window (`periodic=False`) in F32."""
    positions = np.arange(window_length, dtype=np.float64)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * positions / (window_length - 1))
    return window.astype(np.float32)


def frontend_tables(feature_extractor: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mel_fb, window)`` in the checkpoint's PyTorch layout."""
    n_fft = int(feature_extractor["n_fft"])
    n_mels = int(feature_extractor["feature_size"])
    sampling_rate = int(feature_extractor["sampling_rate"])
    win_length = int(feature_extractor["win_length"])
    mel_fb = mel_filter_bank(
        n_fft // 2 + 1,
        n_mels,
        0.0,
        sampling_rate / 2,
        sampling_rate,
    )
    return np.ascontiguousarray(mel_fb.T), hann_window(win_length)
