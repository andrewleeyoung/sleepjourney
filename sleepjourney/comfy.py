"""Minimal ComfyUI API client: start the server, queue API-format workflows, fetch outputs."""
from __future__ import annotations

import io
import subprocess
import time
import uuid
from pathlib import Path

import requests

from .config import Paths

BASE = "http://127.0.0.1:8188"


class ComfyError(RuntimeError):
    pass


class Comfy:
    def __init__(self, paths: Paths, log_dir: Path):
        self.paths = paths
        self.log_dir = log_dir
        self.proc: subprocess.Popen | None = None
        self.client_id = f"sleepjourney-{uuid.uuid4().hex[:8]}"

    # ------------------------------------------------------------ lifecycle
    def is_up(self) -> bool:
        try:
            requests.get(f"{BASE}/system_stats", timeout=2).raise_for_status()
            return True
        except requests.RequestException:
            return False

    def start(self, timeout_s: int = 240) -> None:
        if self.is_up():
            return
        if not self.paths.comfy_python.exists():
            raise ComfyError(f"ComfyUI not found at {self.paths.comfy_root}. Run setup.bat.")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_dir / "comfyui.log", "ab")
        self.proc = subprocess.Popen(
            [str(self.paths.comfy_python), "-s", "ComfyUI\\main.py", "--windows-standalone-build",
             "--disable-auto-launch", "--port", "8188"],
            cwd=str(self.paths.comfy_root), stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise ComfyError(f"ComfyUI exited early; see {self.log_dir / 'comfyui.log'}")
            if self.is_up():
                return
            time.sleep(1)
        raise ComfyError("ComfyUI did not start in time")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def free_memory(self) -> None:
        """Ask ComfyUI to unload models so another GPU job (LLM, depth) has the VRAM."""
        try:
            requests.post(f"{BASE}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
        except requests.RequestException:
            pass

    # ------------------------------------------------------------ jobs
    def upload_image(self, png_bytes: bytes, name: str) -> str:
        r = requests.post(
            f"{BASE}/upload/image",
            files={"image": (name, png_bytes, "image/png")},
            data={"overwrite": "true", "type": "input"},
            timeout=60,
        )
        r.raise_for_status()
        info = r.json()
        sub = info.get("subfolder") or ""
        return f"{sub}/{info['name']}" if sub else info["name"]

    def run(self, workflow: dict, timeout_s: int = 1800) -> dict:
        r = requests.post(f"{BASE}/prompt", json={"prompt": workflow, "client_id": self.client_id}, timeout=60)
        if r.status_code != 200:
            raise ComfyError(f"ComfyUI rejected the workflow: {r.text[:2000]}")
        pid = r.json()["prompt_id"]
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            time.sleep(1)
            h = requests.get(f"{BASE}/history/{pid}", timeout=30).json()
            if pid in h:
                status = h[pid].get("status", {})
                if status.get("status_str") == "error":
                    msgs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
                    raise ComfyError(f"generation failed: {msgs[-1][1] if msgs else status}")
                if status.get("completed"):
                    return h[pid]["outputs"]
        raise ComfyError("generation timed out")

    def fetch(self, file_info: dict) -> bytes:
        r = requests.get(
            f"{BASE}/view",
            params={"filename": file_info["filename"], "subfolder": file_info.get("subfolder", ""),
                    "type": file_info.get("type", "output")},
            timeout=120,
        )
        r.raise_for_status()
        return r.content

    def first_output(self, outputs: dict, kind: str) -> bytes:
        """kind is 'images' or 'audio'."""
        for node_out in outputs.values():
            files = node_out.get(kind)
            if files:
                return self.fetch(files[0])
        raise ComfyError(f"workflow produced no {kind}")


def as_bytesio(data: bytes) -> io.BytesIO:
    return io.BytesIO(data)
