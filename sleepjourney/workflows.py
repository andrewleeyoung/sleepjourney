"""API-format ComfyUI workflows, built in code so prompts, sizes and seeds are easy to set.

Node graphs mirror the official ComfyUI templates:
  - Stable Audio Open 1.0 (audio_stable_audio_example)
  - FLUX.2 klein 4B distilled text-to-image (image_flux2_klein_text_to_image)
  - FLUX.2 klein image extend via edit + ReferenceLatent (templates_doc_workbox_klein_9b_image_extend)
"""
from __future__ import annotations

from .config import AUDIO_CKPT, AUDIO_CLIP, FLUX_CLIP, FLUX_VAE


def stable_audio(prompt: str, seconds: float, seed: int, prefix: str, negative: str = "") -> dict:
    return {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": AUDIO_CKPT}},
        "10": {"class_type": "CLIPLoader", "inputs": {"clip_name": AUDIO_CLIP, "type": "stable_audio"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["10", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["10", 0]}},
        "11": {"class_type": "EmptyLatentAudio", "inputs": {"seconds": float(seconds), "batch_size": 1}},
        "3": {"class_type": "KSampler", "inputs": {
            "seed": int(seed), "steps": 50, "cfg": 4.98, "sampler_name": "dpmpp_3m_sde_gpu",
            "scheduler": "exponential", "denoise": 1.0, "model": ["4", 0], "positive": ["6", 0],
            "negative": ["7", 0], "latent_image": ["11", 0]}},
        "12": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "19": {"class_type": "SaveAudio", "inputs": {"filename_prefix": prefix, "audio": ["12", 0]}},
    }


def _flux_loaders(unet: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": FLUX_CLIP, "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": FLUX_VAE}},
    }


def _flux_sampling(width: int, height: int, seed: int, prefix: str, pos: list, neg: list) -> dict:
    return {
        "10": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": pos, "negative": neg, "cfg": 1.0}},
        "11": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "12": {"class_type": "Flux2Scheduler", "inputs": {"steps": 4, "width": width, "height": height}},
        "13": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "14": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "15": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["13", 0], "guider": ["10", 0], "sampler": ["11", 0], "sigmas": ["12", 0],
            "latent_image": ["14", 0]}},
        "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["3", 0]}},
        "17": {"class_type": "SaveImage", "inputs": {"images": ["16", 0], "filename_prefix": prefix}},
    }


def flux_text_to_image(unet: str, prompt: str, width: int, height: int, seed: int, prefix: str) -> dict:
    wf = _flux_loaders(unet)
    wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}}
    wf["6"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}}
    wf.update(_flux_sampling(width, height, seed, prefix, ["5", 0], ["6", 0]))
    return wf


def flux_edit(unet: str, image_name: str, instruction: str, width: int, height: int, seed: int,
              prefix: str) -> dict:
    """Edit an uploaded image (used to fill a green outpaint area with new landscape)."""
    wf = _flux_loaders(unet)
    wf["4"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": instruction, "clip": ["2", 0]}}
    wf["6"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}}
    wf["7"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["3", 0]}}
    wf["8"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["5", 0], "latent": ["7", 0]}}
    wf["9"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent": ["7", 0]}}
    wf.update(_flux_sampling(width, height, seed, prefix, ["8", 0], ["9", 0]))
    return wf
