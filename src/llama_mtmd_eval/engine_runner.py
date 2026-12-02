"""Run the ocr-engine CLI for a case and return the raw OCR text.

The engine takes the same GGUF pair as llama-mtmd-cli and applies the model's release
settings itself (prompt, tiling, repetition guard, token limit), so the command carries
no sampling options: it is the release regime the HF baselines were measured in.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from .config import Config
from .models import ModelSpec
from .scoring import strip_grounding

RUN_TIMEOUT = 300  # seconds


def build_cmd(spec: ModelSpec, image: Path, cfg: Config) -> list[str]:
    return [
        str(cfg.engine_bin),
        str(image),
        "--lm", str(cfg.gguf(spec.llama.gguf)),
        "--mmproj", str(cfg.gguf(spec.llama.mmproj)),
    ]


def run_engine(spec: ModelSpec, image: Path, cfg: Config) -> str:
    cmd = build_cmd(spec, image, cfg)
    try:
        result = subprocess.run(cmd, capture_output=True, text=False, timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired as e:
        stderr = e.stderr.decode("utf-8", errors="replace") if e.stderr else ""
        raise RuntimeError(f"ocr-engine timed out after {RUN_TIMEOUT}s\n{stderr}")
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ocr-engine failed ({result.returncode})\n{stderr}")
    output = result.stdout.decode("utf-8", errors="replace").strip()
    visible = strip_grounding(output) if spec.engine.strip_grounding else output
    if not visible.strip():
        raise RuntimeError("ocr-engine produced no output on stdout"
                           + (" (after grounding strip)" if output else ""))
    return output
