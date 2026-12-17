"""Turn a prompt into a scene plan with the local LLM (Ollama). Falls back to a built-in plan."""
from __future__ import annotations

import json

import requests

OLLAMA = "http://127.0.0.1:11434"

PLAN_INSTRUCTIONS = """You design calm sleep soundscapes and visuals.
Journey: "{prompt}". Segments in order: {segments}.
Return JSON only, with keys:
  "base_layers": 2 sound layers that play the whole time (each: {{"sound": short concrete sound description for an audio generator, "gain_db": number between -24 and -6}}),
  "segment_layers": one object per segment, same order, each {{"segment": name, "layers": 2 layers like above}},
  "visual_style": one sentence describing lighting, colour and mood of the view (night time, calm),
  "segment_visuals": one sentence per segment describing the landscape seen from high above.
Sounds must be steady and soothing: no voices, no music, no sudden events, no horns or whistles."""


def fallback_plan(prompt: str, segments: list[str]) -> dict:
    return {
        "base_layers": [
            {"sound": "steady low airplane cabin hum, soft white noise, distant engine drone", "gain_db": -10},
            {"sound": "soft wind rushing past an aircraft window, smooth and continuous", "gain_db": -16},
        ],
        "segment_layers": [
            {"segment": s, "layers": [
                {"sound": f"gentle ambient atmosphere of {s}, calm, continuous, field recording", "gain_db": -14},
                {"sound": "light rain pattering on a window, steady and soft", "gain_db": -20},
            ]} for s in segments
        ],
        "visual_style": "moonlit night, deep blue and silver tones, soft haze, calm and serene",
        "segment_visuals": [f"{s} seen from high above, Appalachian ridgelines" for s in segments],
        "_source": "fallback",
    }


def make_plan(prompt: str, segments: list[str], model: str, timeout_s: int = 300) -> dict:
    body = {
        "model": model,
        "prompt": PLAN_INSTRUCTIONS.format(prompt=prompt, segments=", ".join(segments)),
        "format": "json",
        "stream": False,
        "keep_alive": 0,  # unload right away so ComfyUI gets the whole GPU
        "options": {"temperature": 0.7},
    }
    try:
        r = requests.post(f"{OLLAMA}/api/generate", json=body, timeout=timeout_s)
        r.raise_for_status()
        plan = json.loads(r.json()["response"])
        _validate(plan, segments)
        plan["_source"] = model
        return plan
    except Exception as exc:  # noqa: BLE001 - any failure falls back to a safe plan
        plan = fallback_plan(prompt, segments)
        plan["_fallback_reason"] = str(exc)[:300]
        return plan


def _validate(plan: dict, segments: list[str]) -> None:
    assert isinstance(plan.get("base_layers"), list) and plan["base_layers"]
    seg = plan.get("segment_layers")
    assert isinstance(seg, list) and len(seg) == len(segments)
    vis = plan.get("segment_visuals")
    assert isinstance(vis, list) and len(vis) == len(segments)
    for layer in plan["base_layers"] + [l for s in seg for l in s["layers"]]:
        assert isinstance(layer.get("sound"), str)
        layer["gain_db"] = float(max(-30.0, min(-3.0, float(layer.get("gain_db", -14)))))
