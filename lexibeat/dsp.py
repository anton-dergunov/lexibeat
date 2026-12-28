"""The two signal operations everything else needs, and the reason librosa is not a dependency.

`librosa.resample(..., res_type="soxr_hq")` called soxr anyway, and `librosa.effects.trim` is a
framed RMS threshold. Between them they were the only reason the music path imported librosa — and
with it numba and llvmlite, most of a 534 MB environment — to render a bed that contains no speech
at all. Calling soxr directly and framing in numpy costs nothing and leaves librosa an optional
dependency of the local voice backends, where a mel spectrogram is genuinely wanted.

**There is no time-stretch and no pitch-shift.** A processed voice sounds metallic, slowed or hurried,
and nothing here needs one: a line longer than its bar is given another bar (`arrange.py`).
"""

from __future__ import annotations

import numpy as np
import soxr


def resample(audio: np.ndarray, orig_sr: float, target_sr: float) -> np.ndarray:
    """High-quality rate conversion. ``target_sr`` may be fractional: pitch is shifted by lying
    about the rate, and the ratio is what matters."""
    if abs(float(orig_sr) - float(target_sr)) < 1e-9:
        return np.asarray(audio, dtype=np.float32)
    converted = soxr.resample(np.asarray(audio, dtype=np.float32),
                              float(orig_sr), float(target_sr), quality="HQ")
    return np.asarray(converted, dtype=np.float32)


def trim(audio: np.ndarray, top_db: float = 32.0,
         frame: int = 1024, hop: int = 256) -> np.ndarray:
    """Cut leading and trailing silence. Same framing and ``top_db`` convention as librosa's."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size < frame:
        return audio
    count = 1 + (audio.size - frame) // hop
    windows = np.lib.stride_tricks.as_strided(
        audio, shape=(count, frame),
        strides=(audio.strides[0] * hop, audio.strides[0]))
    power = np.mean(np.square(windows, dtype=np.float64), axis=1)
    reference = float(power.max())
    if reference <= 0:
        return audio
    loud = np.flatnonzero(power >= reference * 10 ** (-top_db / 10.0))
    if not loud.size:
        return audio
    start = int(loud[0]) * hop
    end = min(audio.size, int(loud[-1]) * hop + frame)
    trimmed = audio[start:end]
    return trimmed if trimmed.size else audio
