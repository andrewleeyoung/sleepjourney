# sleepjourney

Turns a prompt into a long-form sleep video (8 to 12 hours) with generated soundscapes, binaural tones and slowly evolving "journey" visuals. Everything runs locally on a Windows PC with an NVIDIA GPU; no subscriptions.

**Status:** setup script and proof of concept ready. Next: the full journey pipeline (8 to 12 hour renders).

## Requirements

- Windows 10 or 11 with `winget` (App Installer)
- NVIDIA RTX GPU with 12 GB VRAM or more, driver 580 or newer
- 32 GB RAM (64 GB lets the setup pick the higher-quality 14B video files)
- About 150 GB free on an SSD in the folder you choose
- A free Hugging Face account (two models need a one-time license click)

## Setup

1. Download this repository: on GitHub, **Code > Download ZIP**, then extract it anywhere (or `git clone` it if Git is already installed).
2. Before you start, on Hugging Face:
   - accept the license at <https://huggingface.co/stabilityai/stable-audio-open-1.0>
   - open <https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8> and accept if asked
   - create a **Read** token at <https://huggingface.co/settings/tokens>
3. Double-click `setup.bat`. If Windows SmartScreen warns, choose **More info > Run anyway**.
4. Pick your working folder when asked. Everything sleepjourney installs or creates goes there, except the base tools, which winget installs system-wide.
5. Paste the Hugging Face token when asked (hidden input; saved encrypted for your Windows account only).
6. Wait. Downloads total about 60 GB and resume if interrupted; just run `setup.bat` again.

At the end you get a pass/fail report in `<your folder>\logs\setup-report.md` and a 30-second test soundscape to listen to.

### Options

```
setup.bat -Root "D:\SleepJourney"   use this folder without asking
setup.bat -CheckOnly                only rerun the health checks
setup.bat -SkipQuality              skip the Wan 2.2 14B video models (about 20 GB)
setup.bat -SkipSmokeTest            skip the ComfyUI and LLM generation tests
```

## Proof of concept

After setup passes, open a terminal in this folder and run:

```
sleepjourney.bat poc "Appalachian midnight flight over the Blue Ridge"
```

Options: `--segments "drizzle storm,deep foggy forest,rocky mountain pass"` (journey order), `--minutes 2`,
`--speed 1.0` (camera pixels per frame; 1.0 crosses the screen in about a minute), `--seed 123`,
`--carrier 200 --beat-start 10 --beat-end 3` (binaural), `--no-binaural`.

What it does: plans the scene with the local LLM, generates sound stems with Stable Audio Open and makes
each one loop seamlessly, paints one long continuous landscape strip with FLUX.2 klein (each tile extends the
last), estimates depth for atmospheric haze, mixes the soundscape with binaural tones at about -27 LUFS, and
renders a slow flyover with drifting cloud layers to AV1.

Output goes to `<your folder>\renders\poc-<date-time>\`: `sleepjourney_poc.mp4`, `report.md` (timings and
quality scores), the tiles and strip, the stems, and `soundscape.wav`.

## What setup installs

| Piece | Where | Purpose |
| --- | --- | --- |
| 7-Zip, Git, Python 3.12, FFmpeg, Ollama | system (winget) | base tools |
| ComfyUI v0.43.0 portable (NVIDIA) | `<folder>\ComfyUI_windows_portable` | runs the image, video and audio models |
| ComfyUI-Manager, ComfyUI-GGUF | ComfyUI custom nodes | maintenance; loader for quantized 14B video models |
| Stable Audio Open 1.0 + T5 | ComfyUI models | soundscape stems |
| FLUX.2 klein 4B + Qwen3 4B encoder + VAE | ComfyUI models | still images and terrain tiles |
| Wan 2.2 TI2V 5B, Wan 2.2 I2V 14B GGUF (Q5_K_M, or Q4_K_M under 48 GB RAM) | ComfyUI models | video loops and overlays |
| `qwen3:8b` | `<folder>\ollama-models` | scene planner LLM |
| Python venv | `<folder>\venv` | sleepjourney pipeline code |

## Health checks

GPU and driver, RAM, free disk, AV1 hardware encode speed, ComfyUI start-up, a 30-second Stable Audio generation through the ComfyUI API, and a JSON scene plan from the local LLM.

## Licenses to know

- Wan 2.2: Apache 2.0. FLUX.2 klein 4B: Apache 2.0.
- Stable Audio Open 1.0: Stability AI Community License (free commercial use for individuals and small businesses; read its revenue terms before monetizing).
- Do not swap in FLUX.1 dev: its license is non-commercial.
