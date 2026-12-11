"""Run an HF reference OCR model and return its raw output.

All three families are DeepSeek-OCR-style custom-code models loaded via
`AutoModel(..., trust_remote_code=True)` and driven with `model.infer(tokenizer,
prompt, image_file, base_size, image_size, crop_mode, eval_mode, **kwargs)`.

torch/transformers are imported lazily so the base (llama/compare) env never needs
them. Because the two families pin incompatible transformers versions, this module
guards at runtime: it derives the active env from `transformers.__version__` and
refuses a model whose `hf.env` doesn't match, with an actionable `uv sync` message.

The reference regime is the ORIGINAL one: the shipped bf16 weights driven exactly as each
model's own demo code runs them (`.to(torch.bfloat16)` + the internal autocast). Baselines
must never come from a modified regime (an earlier fp32-weights load made llama.cpp bf16
look artificially behind). On a non-CUDA box a device shim routes
`.cuda()`/`autocast("cuda")` -> CPU (an APPROXIMATE score, not an authoritative baseline).

PYTORCH_JIT is disabled so the custom code's `@torch.jit.script` (quick_gelu) runs eager
instead of nvrtc-JIT-compiling a kernel — nvrtc rejects newer GPU archs (e.g. GB10 /
Blackwell: "invalid value for --gpu-architecture"). Must be set before torch imports.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYTORCH_JIT", "0")

from .models import ModelSpec

# transformers version -> which conflict-extra env is active.
_ENV_BY_VERSION_PREFIX = {"4.46": "hf-deepseek", "4.57": "hf-unlimited", "4.52": "hf-unlimited2"}
_CROP_BY_MODE = {"auto": None, "gundam": True, "base": False}
# DeepSeek-OCR's view modes as its infer() takes them: (base_size, image_size, crop_mode)
_DSOCR_MODES = {"tiny": (512, 512, False), "small": (640, 640, False), "base": (1024, 1024, False),
                "large": (1280, 1280, False), "gundam": (1024, 640, True), "auto": (1024, 640, True)}


@dataclass
class HFResult:
    text: str
    device: str
    approximate: bool   # True when not run on CUDA (score is indicative, not a baseline)


def active_env() -> str | None:
    """The conflict-extra the current venv satisfies, or None (incl. torch-free base)."""
    try:
        import transformers
    except ImportError:
        return None
    for prefix, env in _ENV_BY_VERSION_PREFIX.items():
        if transformers.__version__.startswith(prefix):
            return env
    return None


def _resolve_device(requested: str) -> str:
    import torch
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
        return "cuda"
    return "cpu"   # mps/cpu -> CPU shim path (vanilla custom code is unreliable on MPS)


def _install_cpu_shim() -> None:
    """Route the model's hardcoded CUDA calls to CPU so the vanilla code runs off-GPU."""
    import torch
    torch.Tensor.cuda = lambda self, *a, **k: self  # type: ignore[assignment]
    torch.cuda.is_available = lambda: False          # type: ignore[assignment]
    _orig_autocast = torch.autocast

    def _cpu_autocast(device_type="cpu", **k):
        return _orig_autocast("cpu", **k)

    torch.autocast = _cpu_autocast                   # type: ignore[assignment]


def run_hf(spec: ModelSpec, model_dir: Path, images: list[Path], device: str = "auto", mode: str | None = None) -> HFResult:
    active = active_env()
    if spec.hf.env != active:
        raise SystemExit(
            f"model '{spec.key}' needs env '{spec.hf.env}' but the active transformers "
            f"env is '{active or 'none (torch-free base)'}'. Re-sync: `uv sync --extra {spec.hf.env}`"
        )

    import torch
    from transformers import AutoModel, AutoTokenizer, GenerationConfig

    dev = _resolve_device(device)
    if dev != "cuda":
        _install_cpu_shim()

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    tok.pad_token = tok.eos_token
    # original shipped weights (bf16), as the reference demos load them
    model = AutoModel.from_pretrained(
        str(model_dir), trust_remote_code=True, use_safetensors=True,
        attn_implementation="eager", torch_dtype=torch.bfloat16,
    ).eval()
    model = model.cuda() if dev == "cuda" else model.to("cpu")

    hf = spec.hf
    for k in hf.generation_config_unset:
        setattr(model.generation_config, k, getattr(GenerationConfig(), k))
    kwargs = dict(hf.infer_kwargs)
    if len(images) > 1:   # the release's guard window for several pages
        kwargs["ngram_window"] = kwargs.pop("ngram_window_pages", kwargs.get("ngram_window"))
    else:
        kwargs.pop("ngram_window_pages", None)
    image_file = [str(i) for i in images] if len(images) > 1 else str(images[0])
    with tempfile.TemporaryDirectory() as out:  # infer() always mkdirs output_path
        if len(images) > 1 and hf.prompt_pages:
            text = model.infer_multi(tok, prompt=hf.prompt_pages, image_files=image_file, output_path=out,
                                     image_size=hf.base_size, **kwargs)[0]
            return HFResult(text=text.strip(), device=dev, approximate=(dev != "cuda"))
        if mode in _DSOCR_MODES and spec.family == "deepseek-ocr":
            base_size, image_size, crop_mode = _DSOCR_MODES[mode]
        elif mode and mode not in _CROP_BY_MODE:
            raise RuntimeError(f"{spec.label} has no {mode} mode")
        else:
            base_size, image_size, crop_mode = hf.base_size, hf.image_size, _CROP_BY_MODE[mode] if mode else hf.crop_mode
        text = model.infer(
            tok, prompt=hf.prompt, image_file=image_file, output_path=out,
            base_size=base_size, image_size=image_size, crop_mode=crop_mode,
            eval_mode=hf.eval_mode, **kwargs,
        )
    return HFResult(text=text if spec.convert else text.strip(), device=dev, approximate=(dev != "cuda"))
