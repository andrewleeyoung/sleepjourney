"""Locate the sleepjourney working folder, ComfyUI and model files on this PC."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

CONFIG_FILE = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "sleepjourney" / "config.json"

# Candidate model files, best first. The first one that exists is used.
FLUX_UNET_CANDIDATES = ["flux-2-klein-4b-fp8.safetensors", "flux-2-klein-4b.safetensors"]
FLUX_CLIP = "qwen_3_4b.safetensors"
FLUX_VAE = "flux2-vae.safetensors"
AUDIO_CKPT = "stable-audio-open-1.0.safetensors"
AUDIO_CLIP = "t5-base.safetensors"


@dataclass
class Paths:
    root: Path
    comfy_root: Path
    comfy_dir: Path
    comfy_python: Path
    renders: Path
    ollama_model: str = "qwen3:8b"

    @property
    def models(self) -> Path:
        return self.comfy_dir / "models"

    def flux_unet(self) -> str:
        for name in FLUX_UNET_CANDIDATES:
            if (self.models / "diffusion_models" / name).exists():
                return name
        raise FileNotFoundError(
            "No FLUX.2 klein 4B model found in ComfyUI/models/diffusion_models. Run setup.bat again."
        )


def load(root_override: str | None = None) -> Paths:
    data = {}
    if CONFIG_FILE.exists():
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8-sig"))
    root = root_override or os.environ.get("SLEEPJOURNEY_ROOT") or data.get("root")
    if not root:
        raise SystemExit(
            f"sleepjourney is not set up yet ({CONFIG_FILE} missing). Run setup.bat first, "
            "or pass --root <folder>."
        )
    root_p = Path(root)
    comfy_root = root_p / "ComfyUI_windows_portable"
    paths = Paths(
        root=root_p,
        comfy_root=comfy_root,
        comfy_dir=comfy_root / "ComfyUI",
        comfy_python=comfy_root / "python_embeded" / "python.exe",
        renders=root_p / "renders",
        ollama_model=data.get("ollama_model", "qwen3:8b"),
    )
    paths.renders.mkdir(parents=True, exist_ok=True)
    return paths
