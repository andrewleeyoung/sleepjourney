"""Estimate a depth map for a long landscape strip.

Runs inside ComfyUI's embedded Python (which already has torch with CUDA and transformers):
    python_embeded\\python.exe -s depth_worker.py strip.png depth.npy

Uses Depth Anything V2 Small (Apache 2.0). Output: float32 array (H, W), 1.0 = nearest.
"""
import sys

import numpy as np
from PIL import Image

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def main(src: str, dst: str) -> None:
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    pipe = pipeline("depth-estimation", model=MODEL, device=device)
    img = Image.open(src).convert("RGB")
    w, h = img.size
    win = min(w, int(h * 16 / 9))
    step = win // 2
    acc = np.zeros((h, w), np.float32)
    weight = np.zeros((h, w), np.float32)
    ramp = np.minimum(np.linspace(0, 1, win), np.linspace(1, 0, win)) * 2
    ramp = np.clip(ramp, 0.05, 1).astype(np.float32)[None, :]
    x = 0
    while True:
        x0 = min(x, w - win)
        crop = img.crop((x0, 0, x0 + win, h))
        d = pipe(crop)["predicted_depth"]
        d = d.squeeze().float().cpu().numpy()
        d = np.array(Image.fromarray(d).resize((win, h), Image.BILINEAR), np.float32)
        d = (d - np.percentile(d, 2)) / max(np.percentile(d, 98) - np.percentile(d, 2), 1e-6)
        d = np.clip(d, 0, 1)
        acc[:, x0:x0 + win] += d * ramp
        weight[:, x0:x0 + win] += ramp
        if x0 + win >= w:
            break
        x += step
    np.save(dst, (acc / np.maximum(weight, 1e-6)).astype(np.float32))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
