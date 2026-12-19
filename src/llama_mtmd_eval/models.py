"""Model registry — one entry per family carrying BOTH the llama.cpp side and the
HF reference side, loaded from cases/models.toml.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from .config import CASES_DIR, repo_data_file


@dataclass(frozen=True)
class LlamaSpec:
    gguf: str
    mmproj: str
    prompt: str = "Free OCR."
    n_predict: int = 2048
    n_ctx: int | None = None
    # Keep DRY weak (long allowed length, small window) or it garbles the
    # legitimate repetition in dense HTML tables.
    dry: bool = False
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = -1
    strip_grounding: bool = False


@dataclass(frozen=True)
class EngineSpec:
    """ocr-engine runs the GGUFs of the llama side, or its own when the model has no llama
    side, with the model's release settings (prompt, tiling, guard), which are the HF reference's."""
    strip_grounding: bool = False
    gguf: str | None = None
    mmproj: str | None = None


@dataclass(frozen=True)
class HFSpec:
    dir: str
    env: str              # "hf-deepseek" | "hf-unlimited" | "hf-unlimited2" (which conflict-extra it needs)
    prompt: str
    base_size: int = 1024
    image_size: int = 640
    crop_mode: bool | None = True
    eval_mode: bool = True
    strip_grounding: bool = False
    infer_kwargs: dict = field(default_factory=dict)
    prompt_pages: str | None = None   # Unlimited-OCR: several pages go through infer_multi() with this prompt
    generation_config_unset: list = field(default_factory=list)   # keys of the model folder's generation config not applied


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    family: str
    llama: LlamaSpec | None            # None: llama.cpp does not run this model
    hf: HFSpec
    engine: EngineSpec | None = None   # None: ocr-engine does not run this model yet
    convert: str | None = None         # the raw output is converted before scoring: "unlimited-ocr-2"

    def gguf_pair(self, source: str) -> tuple[str, str]:
        e = self.engine
        if source == "engine" and e and e.gguf:
            return e.gguf, e.mmproj
        return self.llama.gguf, self.llama.mmproj

    def for_quant(self, quant: str) -> "ModelSpec":
        """ocr-engine with a quantized language model, <name>-<quant>.gguf beside the bf16 file."""
        gguf, mmproj = self.gguf_pair("engine")
        return replace(self, engine=replace(self.engine, gguf=gguf.replace("-bf16.gguf", f"-{quant}.gguf"), mmproj=mmproj))


def load_models(path: Path | None = None) -> dict[str, ModelSpec]:
    path = repo_data_file(path or (CASES_DIR / "models.toml"))
    with open(path, "rb") as f:
        raw = tomllib.load(f)["models"]
    out: dict[str, ModelSpec] = {}
    for key, m in raw.items():
        out[key] = ModelSpec(
            key=key,
            label=m["label"],
            family=m["family"],
            llama=LlamaSpec(**m["llama"]) if "llama" in m else None,
            hf=HFSpec(**m["hf"]),
            engine=EngineSpec(**m["engine"]) if "engine" in m else None,
            convert=m.get("convert"),
        )
    return out
