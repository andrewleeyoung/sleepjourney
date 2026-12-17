"""Offline end-to-end test of the POC with a fake ComfyUI (no GPU or models needed).

    python -m pytest tests/test_offline.py   (or: python tests/test_offline.py)
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sleepjourney import audio, config, flyover, poc  # noqa: E402


class FakeComfy:
    def __init__(self, paths, log_dir):
        self.n = 0
        self.uploads = {}

    def is_up(self):
        return True

    def start(self):
        pass

    def stop(self):
        pass

    def free_memory(self):
        pass

    def upload_image(self, png, name):
        self.uploads[name] = png
        return name

    def run(self, wf):
        # sanity-check the workflow graph: every link points at an existing node
        for nid, node in wf.items():
            for v in node["inputs"].values():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                    assert v[0] in wf, f"node {nid} links to missing node {v[0]}"
        return wf

    def first_output(self, wf, kind):
        self.n += 1
        rng = np.random.default_rng(self.n)
        if kind == "audio":
            sec = wf["11"]["inputs"]["seconds"]
            x = (rng.normal(size=(int(sec * 44100), 2)) * 0.05).astype(np.float32)
            buf = io.BytesIO()
            sf.write(buf, x, 44100, format="FLAC")
            return buf.getvalue()
        w, h = wf["14"]["inputs"]["width"], wf["14"]["inputs"]["height"]
        if "4" in wf:  # edit: start from the uploaded canvas, fill the green with new "terrain"
            canvas = np.asarray(Image.open(io.BytesIO(self.uploads[wf["4"]["inputs"]["image"]])).convert("RGB")).copy()
            green = (canvas[..., 1] == 255) & (canvas[..., 0] == 0)
            fill = (flyover.periodic_noise(h, w, self.n) * 120 + 40).astype(np.uint8)
            canvas[green] = np.stack([fill * 0.6, fill * 0.7, fill], -1)[green].astype(np.uint8)
            img = canvas
        else:
            fill = (flyover.periodic_noise(h, w, self.n) * 120 + 40).astype(np.uint8)
            img = np.stack([fill * 0.6, fill * 0.7, fill], -1).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        return buf.getvalue()


def test_poc_offline(tmp_path=None):
    tmp = Path(tmp_path or "/tmp/sj_offline")
    tmp.mkdir(parents=True, exist_ok=True)
    comfy_dir = tmp / "ComfyUI_windows_portable" / "ComfyUI" / "models" / "diffusion_models"
    comfy_dir.mkdir(parents=True, exist_ok=True)
    (comfy_dir / "flux-2-klein-4b-fp8.safetensors").write_bytes(b"x")
    paths = config.load(str(tmp))
    poc.Comfy = FakeComfy
    poc.planner.OLLAMA = "http://127.0.0.1:9"  # force the fallback plan
    out = poc.run(paths, "Appalachian midnight flight", ["drizzle storm", "deep foggy forest"],
                  minutes=0.25, speed=3.0, fps=24, seed=7,
                  binaural_cfg={"carrier_hz": 200, "beat_start_hz": 10, "beat_end_hz": 3, "glide_s": 20,
                                "level_db": -18})
    assert out.exists() and out.stat().st_size > 10_000
    report = json.loads((out.parent / "report.json").read_text())
    assert report["audio"]["peak_dbfs"] <= -1.0
    assert abs(report["audio"]["soundscape_lufs"] + 27) < 1.0
    assert all(s < 3 for s in report["stem_loop_click_scores"])
    print(json.dumps(report, indent=2))


def test_binaural_beat_frequency():
    n = audio.SR * 4
    tone = audio.binaural(n, 200, 4, 4, 1)
    # beat = phase difference rate between ears; check via the analytic product
    prod = tone[:, 0] * tone[:, 1]
    spec = np.abs(np.fft.rfft(prod))
    freqs = np.fft.rfftfreq(n, 1 / audio.SR)
    low = (freqs > 1) & (freqs < 20)
    assert abs(freqs[low][spec[low].argmax()] - 4) < 0.3


if __name__ == "__main__":
    test_binaural_beat_frequency()
    test_poc_offline()
