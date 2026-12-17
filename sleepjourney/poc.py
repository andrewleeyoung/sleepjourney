"""Proof of concept: a short flyover video with a layered soundscape and binaural tones."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio, flyover, planner, workflows
from .comfy import Comfy
from .config import Paths

STEM_SECONDS = 45.0


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _T:
            def __enter__(self_inner):
                self_inner.s = time.time()

            def __exit__(self_inner, *a):
                timer.t[name] = round(time.time() - self_inner.s, 1)
        return _T()


def run(paths: Paths, prompt: str, segments: list[str], minutes: float, speed: float, fps: int, seed: int,
        binaural_cfg: dict | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    work = paths.renders / f"poc-{stamp}"
    work.mkdir(parents=True, exist_ok=True)
    seconds = minutes * 60
    timer = Timer()
    report: dict = {"prompt": prompt, "segments": segments, "seconds": seconds, "seed": seed}

    def log(msg):
        print(msg, flush=True)
        with open(work / "log.txt", "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    log(f"sleepjourney proof of concept -> {work}")

    # 1. plan --------------------------------------------------------------
    log("1/6 planning the scene with the local LLM")
    with timer("plan"):
        plan = planner.make_plan(prompt, segments, paths.ollama_model)
    (work / "plan.json").write_text(json.dumps(plan, indent=2, default=str), encoding="utf-8")
    log(f"  plan source: {plan.get('_source')}")

    comfy = Comfy(paths, work)
    started_here = not comfy.is_up()
    try:
        log("2/6 starting ComfyUI")
        with timer("comfy_start"):
            comfy.start()

        # 2. sound stems ---------------------------------------------------
        log("3/6 generating sound stems with Stable Audio Open")
        stems_dir = work / "stems"
        stems_dir.mkdir(exist_ok=True)
        stem_specs = [("base", None, l) for l in plan["base_layers"]]
        for si, seg in enumerate(plan["segment_layers"]):
            stem_specs += [("segment", si, l) for l in seg["layers"]]
        loops = []
        with timer("audio_generation"):
            for k, (kind, si, layer) in enumerate(stem_specs, start=1):
                log(f"  stem {k}/{len(stem_specs)}: {layer['sound'][:70]}")
                wf = workflows.stable_audio(layer["sound"] + ", high quality ambient field recording, seamless",
                                            STEM_SECONDS, seed + 100 + k, "sleepjourney_poc/stem",
                                            negative="music, voice, speech, melody, low quality, clipping")
                raw = comfy.first_output(comfy.run(wf), "audio")
                x = audio.trim_silence(audio.decode(raw))
                loop = audio.make_seamless(x)
                sf.write(stems_dir / f"stem_{k:02d}_{kind}.wav", loop, audio.SR)
                loops.append((kind, si, layer, loop))

        # 3. landscape strip ----------------------------------------------
        n_tiles = flyover.tiles_needed(seconds, fps, speed)
        log(f"4/6 painting the landscape strip ({n_tiles} tiles)")
        visuals = plan["segment_visuals"]
        tile_visuals = []
        for t in range(n_tiles):
            seg_pos = t * len(visuals) / n_tiles
            i = min(int(seg_pos), len(visuals) - 1)
            nxt = min(i + 1, len(visuals) - 1)
            if nxt != i and seg_pos - i > 0.6:
                tile_visuals.append(f"a gradual transition from {visuals[i]} into {visuals[nxt]}")
            else:
                tile_visuals.append(visuals[i])
        with timer("strip_generation"):
            strip_res = flyover.build_strip(comfy, paths.flux_unet(), tile_visuals, plan["visual_style"], seed,
                                            work / "strip", log)
        log(f"  seam scores (about 1 to 1.5 = invisible, above 2.5 = likely visible): {strip_res.seam_scores}")
        comfy.free_memory()
    finally:
        if started_here:
            comfy.stop()

    # 4. depth + haze ----------------------------------------------------
    log("5/6 estimating depth and adding atmosphere")
    with timer("depth"):
        depth = flyover.estimate_depth(paths.comfy_python, work / "strip" / "strip.png", work / "strip" / "depth.npy",
                                       log)
        strip = flyover.apply_haze(strip_res.strip, depth)

    # 5. mix audio -----------------------------------------------------------
    log("6/6 mixing audio and rendering video")
    n = int(seconds * audio.SR)
    seg_len = n // max(len(segments), 1)
    layers = []
    for kind, si, layer, loop in loops:
        if kind == "base":
            layers.append(audio.Layer(loop, layer["gain_db"]))
        else:
            layers.append(audio.Layer(loop, layer["gain_db"], start=si * seg_len,
                                      end=n if si == len(segments) - 1 else (si + 1) * seg_len))
    with timer("audio_mix"):
        xfade = min(30.0, seconds / max(len(segments), 1) / 3)
        mixed, audio_info = audio.mix(layers, n, seed, xfade_s=xfade, binaural_cfg=binaural_cfg)
        wav = work / "soundscape.wav"
        sf.write(wav, mixed, audio.SR, subtype="PCM_24")

    # 6. render ------------------------------------------------------------
    out = work / "sleepjourney_poc.mp4"
    with timer("render"):
        video_info = flyover.render(strip, wav, out, seconds, fps, speed, seed, log)

    report.update({
        "timings_s": timer.t,
        "audio": audio_info,
        "stem_loop_click_scores": [round(audio.seam_click_score(l[3]), 2) for l in loops],
        "strip": {"tiles": n_tiles, "width_px": int(strip.shape[1]), "seam_scores": strip_res.seam_scores,
                  "depth_model": depth is not None},
        "video": video_info,
        "plan_source": plan.get("_source"),
    })
    (work / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    _write_markdown(work, report)
    log(f"done: {out}")
    return out


def _write_markdown(work: Path, r: dict) -> None:
    t = r["timings_s"]
    lines = [
        "# sleepjourney proof of concept",
        "",
        f"Prompt: {r['prompt']}  ",
        f"Segments: {', '.join(r['segments'])}  ",
        f"Length: {r['seconds'] / 60:.1f} min, seed {r['seed']}",
        "",
        "| Stage | Seconds |",
        "| --- | --- |",
    ] + [f"| {k} | {v} |" for k, v in t.items()] + [
        f"| total | {round(sum(t.values()), 1)} |",
        "",
        "## Quality signals",
        "",
        f"- Tile seam scores (about 1 to 1.5 invisible, above 2.5 likely visible): {r['strip']['seam_scores']}",
        f"- Audio loop click scores (about 1.0 seamless): {r['stem_loop_click_scores']}",
        f"- Loudness: {r['audio']['final_lufs']} LUFS, peak {r['audio']['peak_dbfs']} dBFS",
        f"- Depth model used: {r['strip']['depth_model']}; plan from: {r['plan_source']}",
        f"- Video: {r['video']['encoder']}, {r['video']['file_mb']} MB",
        "",
        "## What to judge by eye and ear",
        "",
        "1. Does the landscape feel like one continuous place? Watch each seam (they pass roughly every "
        f"{(1920 - 768) / (r['video']['speed_px_per_frame'] * r['video']['fps']):.0f} seconds).",
        "2. Is the motion smooth, or does fine detail shimmer?",
        "3. Do the clouds sell the altitude?",
        "4. Is any sound layer obviously synthetic or looping? (Listen on headphones for the binaural tones.)",
    ]
    (work / "report.md").write_text("\n".join(lines), encoding="utf-8")
