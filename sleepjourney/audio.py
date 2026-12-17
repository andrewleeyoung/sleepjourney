"""Soundscape assembly: seamless stems, layered loops, slow gain drift, binaural tones, loudness."""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from scipy.interpolate import CubicSpline
from scipy.signal import resample_poly

SR = 44100


def decode(data: bytes) -> np.ndarray:
    """Decode FLAC/WAV bytes to float32 stereo at 44.1 kHz, shape (n, 2)."""
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g, axis=0).astype(np.float32)
    return x


def trim_silence(x: np.ndarray, thresh_db: float = -50.0) -> np.ndarray:
    """Generated clips often fade out at the end; cut leading/trailing near-silence."""
    env = np.abs(x).max(axis=1)
    thresh = 10 ** (thresh_db / 20) * max(env.max(), 1e-9)
    idx = np.where(env > thresh)[0]
    if idx.size == 0:
        return x
    # also drop the last 1.5 s, where Stable Audio clips tend to taper
    end = max(idx[0] + SR * 5, idx[-1] - int(1.5 * SR))
    return x[idx[0]:end]


def make_seamless(x: np.ndarray, xfade_s: float = 3.0) -> np.ndarray:
    """Equal-power crossfade of the tail into the head; the result loops without a click."""
    n = int(xfade_s * SR)
    if len(x) < 3 * n:
        n = len(x) // 3
    t = np.linspace(0, np.pi / 2, n, dtype=np.float32)[:, None]
    head, tail = x[:n], x[-n:]
    body = x[n:-n].copy()
    joined = tail * np.cos(t) + head * np.sin(t)
    return np.concatenate([body, joined]).astype(np.float32)


def seam_click_score(loop: np.ndarray) -> float:
    """Jump at the wrap point relative to typical sample-to-sample change (1.0 = invisible)."""
    d = np.abs(np.diff(loop, axis=0)).mean()
    jump = np.abs(loop[0] - loop[-1]).mean()
    return float(jump / max(d, 1e-9))


def tile_to(x: np.ndarray, n: int, offset: int = 0) -> np.ndarray:
    idx = (np.arange(n) + offset) % len(x)
    return x[idx]


def slow_gain(n: int, rng: np.random.Generator, depth_db: float = 3.0, period_s: float = 90.0) -> np.ndarray:
    """Smooth random gain drift (linear multiplier), so layers breathe instead of looping audibly."""
    step = max(int(period_s * SR / 4), 1)
    knots_x = np.arange(0, n + step, step)
    knots_y = rng.uniform(-depth_db, depth_db, size=len(knots_x))
    spline = CubicSpline(knots_x, knots_y)
    db = spline(np.arange(n)).astype(np.float32)
    return (10 ** (db / 20)).astype(np.float32)[:, None]


def envelope(n: int, start: int, end: int, fade: int) -> np.ndarray:
    """1.0 between start and end, with equal-power fades of length `fade` centred on each edge."""
    t = np.arange(n, dtype=np.float32)
    f = max(fade, 1)
    rise = np.clip((t - (start - f / 2)) / f, 0, 1) if start > 0 else np.ones(n, dtype=np.float32)
    fall = np.clip(((end + f / 2) - t) / f, 0, 1) if end < n else np.ones(n, dtype=np.float32)
    env = np.sin(np.pi / 2 * rise) * np.sin(np.pi / 2 * fall)
    return env.astype(np.float32)[:, None]


def binaural(n: int, carrier_hz: float, beat_start: float, beat_end: float, glide_s: float) -> np.ndarray:
    """Left ear = carrier; right ear = carrier + beat. Beat glides linearly then holds."""
    t = np.arange(n, dtype=np.float64) / SR
    beat = np.where(t < glide_s, beat_start + (beat_end - beat_start) * t / max(glide_s, 1e-9), beat_end)
    left = np.sin(2 * np.pi * carrier_hz * t)
    right_phase = 2 * np.pi * np.cumsum(carrier_hz + beat) / SR
    right = np.sin(right_phase)
    return np.stack([left, right], axis=1).astype(np.float32)


def loudness(x: np.ndarray) -> float:
    import pyloudnorm as pyln
    return float(pyln.Meter(SR).integrated_loudness(x.astype(np.float64)))


def normalize_lufs(x: np.ndarray, target: float) -> np.ndarray:
    cur = loudness(x)
    if not np.isfinite(cur):
        return x
    return (x * 10 ** ((target - cur) / 20)).astype(np.float32)


def fade_edges(x: np.ndarray, fade_in_s: float, fade_out_s: float) -> np.ndarray:
    y = x.copy()
    a, b = int(fade_in_s * SR), int(fade_out_s * SR)
    if a:
        y[:a] *= np.linspace(0, 1, a, dtype=np.float32)[:, None] ** 2
    if b:
        y[-b:] *= np.linspace(1, 0, b, dtype=np.float32)[:, None] ** 2
    return y


@dataclass
class Layer:
    loop: np.ndarray       # seamless stem
    gain_db: float
    start: int = 0         # samples; segment layers are active between start and end
    end: int | None = None


def mix(layers: list[Layer], n: int, seed: int, xfade_s: float = 30.0, target_lufs: float = -27.0,
        binaural_cfg: dict | None = None) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    out = np.zeros((n, 2), dtype=np.float32)
    for layer in layers:
        offset = int(rng.integers(0, len(layer.loop)))
        sig = tile_to(layer.loop, n, offset) * slow_gain(n, rng) * (10 ** (layer.gain_db / 20))
        end = n if layer.end is None else layer.end
        if layer.start > 0 or end < n:
            sig = sig * envelope(n, layer.start, end, int(xfade_s * SR))
        out += sig
    out = normalize_lufs(out, target_lufs)
    info = {"soundscape_lufs": round(loudness(out), 1)}
    if binaural_cfg:
        tone = binaural(n, binaural_cfg["carrier_hz"], binaural_cfg["beat_start_hz"],
                        binaural_cfg["beat_end_hz"], binaural_cfg["glide_s"])
        tone_rms_target = 10 ** ((target_lufs + binaural_cfg.get("level_db", -18.0)) / 20)
        tone *= tone_rms_target / np.sqrt(np.mean(tone ** 2))
        out += tone
        info["binaural"] = binaural_cfg
    out = fade_edges(out, 10.0, 10.0)
    peak = float(np.abs(out).max())
    if peak > 0.89:  # keep about 1 dB of headroom below full scale
        out *= 0.89 / peak
    info["final_lufs"] = round(loudness(out), 1)
    info["peak_dbfs"] = round(20 * np.log10(max(np.abs(out).max(), 1e-9)), 1)
    return out, info
