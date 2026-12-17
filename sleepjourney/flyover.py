"""2.5D flyover: build one long continuous landscape strip, then fly a camera slowly along it.

Strip: FLUX.2 klein makes the first tile; each next tile is an "image extend" edit that keeps the
right part of the previous tile and paints new landscape into a green area (the method of the
official ComfyUI klein image-extend template). Tiles are colour-matched and feather-blended.

Render: the camera pans along the strip at sub-pixel speed; depth adds atmospheric haze, and two
procedural cloud layers drift faster than the ground, which gives the sense of altitude.
"""
from __future__ import annotations

import io
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .comfy import Comfy
from . import workflows

OUT_W, OUT_H = 1920, 1080
TILE_W, TILE_H = 1920, 1088        # multiples of 16 for FLUX; rendering crops to 1080 rows
KEEP = 768                         # px of the previous tile shown to the model as context
FEATHER = 256                      # px blended at each seam
GREEN = (0, 255, 0)


@dataclass
class StripResult:
    strip: np.ndarray                         # (TILE_H, W, 3) uint8 RGB
    seams: list[int] = field(default_factory=list)
    tile_prompts: list[str] = field(default_factory=list)
    seam_scores: list[float] = field(default_factory=list)


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _decode(data: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    if img.size != (TILE_W, TILE_H):
        img = img.resize((TILE_W, TILE_H), Image.LANCZOS)
    return np.asarray(img).copy()


def color_match(src_region: np.ndarray, ref_region: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Shift target's LAB mean/std so the model's redraw of the known area matches the real one."""
    s = cv2.cvtColor(src_region, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    r = cv2.cvtColor(ref_region, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    t = cv2.cvtColor(target, cv2.COLOR_RGB2LAB).astype(np.float32)
    scale = r.std(0) / np.maximum(s.std(0), 1e-3)
    scale = np.clip(scale, 0.7, 1.4)
    t = (t - s.mean(0)) * scale + r.mean(0)
    return cv2.cvtColor(np.clip(t, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def seam_score(strip: np.ndarray, x: int, search: int = FEATHER, band: int = 4) -> float:
    """Worst column-to-column change near a seam, relative to the strip's typical change.
    About 1 to 1.5 means the seam is statistically invisible; above about 2.5 is likely visible."""
    g = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY).astype(np.float32)
    col_diff = np.abs(np.diff(g, axis=1)).mean(0)
    typical = np.median(col_diff)
    lo, hi = max(x - search, 0), min(x + search, len(col_diff) - band)
    worst = max(col_diff[i:i + band].mean() for i in range(lo, hi))
    return float(worst / max(typical, 1e-6))


def build_strip(comfy: Comfy, unet: str, tile_visuals: list[str], style: str, seed: int,
                workdir: Path, log=print) -> StripResult:
    workdir.mkdir(parents=True, exist_ok=True)
    prompts = []
    first = (f"Aerial photograph from an airplane window at night, high altitude, looking out and down over "
             f"{tile_visuals[0]}. {style}. Photorealistic, wide continuous landscape, horizon in the upper "
             f"third, no aircraft parts, no text, no people.")
    prompts.append(first)
    log(f"  tile 1/{len(tile_visuals)}")
    out = comfy.run(workflows.flux_text_to_image(unet, first, TILE_W, TILE_H, seed, "sleepjourney_poc/tile"))
    strip = _decode(comfy.first_output(out, "images"))
    Image.fromarray(strip).save(workdir / "tile_01.png")
    seams = []
    for i, visual in enumerate(tile_visuals[1:], start=2):
        log(f"  tile {i}/{len(tile_visuals)}")
        known = strip[:, -KEEP:]
        canvas = np.empty((TILE_H, TILE_W, 3), np.uint8)
        canvas[:] = GREEN
        canvas[:, :KEEP] = known
        name = comfy.upload_image(_png(canvas), f"sj_extend_{i:02d}.png")
        instruction = (f"Remove the green part: replace it with more of the same aerial night landscape so the "
                       f"image continues seamlessly from the left side, now showing {visual}. {style}. "
                       f"Keep the left part unchanged, same altitude, perspective, horizon height and lighting.")
        prompts.append(instruction)
        out = comfy.run(workflows.flux_edit(unet, name, instruction, TILE_W, TILE_H, seed + i,
                                            "sleepjourney_poc/tile"))
        gen = _decode(comfy.first_output(out, "images"))
        gen = color_match(gen[:, :KEEP], known, gen)
        Image.fromarray(gen).save(workdir / f"tile_{i:02d}.png")
        # feather the model's redraw of the known area into the real pixels
        alpha = np.ones(KEEP, np.float32)
        alpha[KEEP - FEATHER:] = np.linspace(1, 0, FEATHER)
        alpha = alpha[None, :, None]
        blended = known.astype(np.float32) * alpha + gen[:, :KEEP].astype(np.float32) * (1 - alpha)
        strip = np.concatenate([strip[:, :-KEEP], blended.astype(np.uint8), gen[:, KEEP:]], axis=1)
        seams.append(strip.shape[1] - TILE_W + KEEP - FEATHER // 2)
    Image.fromarray(strip).save(workdir / "strip.png")
    res = StripResult(strip=strip, seams=seams, tile_prompts=prompts)
    res.seam_scores = [round(seam_score(strip, x), 2) for x in seams]
    (workdir / "strip_prompts.json").write_text(json.dumps(prompts, indent=2), encoding="utf-8")
    return res


def estimate_depth(comfy_python: Path, strip_png: Path, out_npy: Path, log=print) -> np.ndarray | None:
    worker = Path(__file__).with_name("depth_worker.py")
    try:
        subprocess.run([str(comfy_python), "-s", str(worker), str(strip_png), str(out_npy)], check=True,
                       timeout=1800, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return np.load(out_npy)
    except Exception as exc:  # noqa: BLE001
        log(f"  depth model unavailable ({exc}); using a top-to-bottom gradient instead")
        return None


def apply_haze(strip: np.ndarray, depth: np.ndarray | None, strength: float = 0.35,
               color=(70, 85, 120)) -> np.ndarray:
    h, w = strip.shape[:2]
    if depth is None:
        depth = np.tile(np.linspace(0, 1, h, dtype=np.float32)[:, None], (1, w))
    far = np.clip(1 - depth, 0, 1) ** 1.5
    a = (strength * far)[..., None]
    out = strip.astype(np.float32) * (1 - a) + np.array(color, np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def periodic_noise(h: int, w: int, seed: int, beta: float = 3.2) -> np.ndarray:
    """Tileable fractal noise in [0, 1] (FFT-filtered white noise on a periodic domain)."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1
    spec = (rng.normal(size=(h, w)) + 1j * rng.normal(size=(h, w))) / f ** (beta / 2)
    n = np.real(np.fft.ifft2(spec)).astype(np.float32)
    n = (n - n.min()) / (n.max() - n.min())
    return n


def cloud_layer(h: int, w: int, seed: int, coverage: float, softness: float) -> np.ndarray:
    n = periodic_noise(h, w, seed)
    a = np.clip((n - (1 - coverage)) / softness, 0, 1)
    return (a ** 1.5).astype(np.float32)


def vignette(h: int, w: int, strength: float = 0.45) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2)
    return (1 - strength * np.clip(r - 0.55, 0, 1) ** 1.5)[..., None].astype(np.float32)


def _sample(src: np.ndarray, x: float, width: int) -> np.ndarray:
    """Sub-pixel horizontal crop (bilinear, via OpenCV); wraps around for periodic layers."""
    w = src.shape[1]
    i = int(math.floor(x))
    frac = float(x - i)
    i %= w
    if i + width + 1 <= w:
        c = src[:, i:i + width + 1]
    else:
        c = np.take(src, np.arange(i, i + width + 1) % w, axis=1)
    m = np.float32([[1, 0, frac], [0, 1, 0]])
    out = cv2.warpAffine(c, m, (width, c.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return out if out.ndim == src.ndim else out[..., None]


_ENCODER: list[str] | None = None
_CANDIDATES = [
    ["-c:v", "av1_nvenc", "-preset", "p5", "-cq", "30", "-pix_fmt", "yuv420p"],
    ["-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "26", "-pix_fmt", "yuv420p"],
    ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"],
]


def pick_encoder() -> list[str]:
    """First encoder that actually works on this machine (a listed NVENC encoder can still fail)."""
    global _ENCODER
    if _ENCODER is not None:
        return _ENCODER
    for cand in _CANDIDATES:
        try:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                                "color=c=black:s=256x256:r=30", "-frames:v", "2", *cand, "-f", "null", "-"],
                               capture_output=True, timeout=60)
        except FileNotFoundError:
            raise SystemExit("ffmpeg not found. Run setup.bat.")
        if r.returncode == 0:
            _ENCODER = cand
            return cand
    raise SystemExit("No working video encoder found in ffmpeg.")


def render(strip: np.ndarray, audio_wav: Path, out_mp4: Path, seconds: float, fps: int, speed_px_per_frame: float,
           seed: int, log=print) -> dict:
    """Render the flyover to out_mp4, muxing the given audio."""
    frames = int(round(seconds * fps))
    strip_f = strip[:OUT_H].astype(np.float32)
    need = OUT_W + 2 + speed_px_per_frame * frames
    if strip_f.shape[1] < need:
        raise ValueError(f"strip too short: {strip_f.shape[1]} px, need {need:.0f}")
    clouds_far = cloud_layer(OUT_H, OUT_W * 2, seed + 1, coverage=0.45, softness=0.35)[..., None] * 0.35
    clouds_near = cloud_layer(OUT_H, OUT_W * 2, seed + 2, coverage=0.30, softness=0.25)[..., None] * 0.45
    cloud_rgb = np.array([150, 160, 185], np.float32)
    vig = vignette(OUT_H, OUT_W)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(fps), "-i", "-",
           "-i", str(audio_wav), *pick_encoder(), "-c:a", "aac", "-b:a", "256k", "-shortest", str(out_mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f in range(frames):
            x = f * speed_px_per_frame
            frame = _sample(strip_f, x, OUT_W)
            for layer, mult in ((clouds_far, 1.8), (clouds_near, 2.7)):
                a = _sample(layer, x * mult + 0.15 * f, OUT_W)
                frame = frame * (1 - a) + cloud_rgb * a
            frame *= vig
            proc.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
            if f % (fps * 10) == 0:
                log(f"  rendered {f / fps:.0f}s / {seconds:.0f}s")
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed while encoding the flyover")
    return {"frames": frames, "fps": fps, "speed_px_per_frame": speed_px_per_frame,
            "encoder": pick_encoder()[1], "file_mb": round(out_mp4.stat().st_size / 1e6, 1)}


def tiles_needed(seconds: float, fps: int, speed_px_per_frame: float) -> int:
    travel = seconds * fps * speed_px_per_frame + 4
    return 1 + max(1, math.ceil(travel / (TILE_W - KEEP)))
