"""Case registry — the evaluation cases (model + image + ground truth + baseline +
tolerances), loaded from cases/cases.toml.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from .config import CASES_DIR, repo_data_file


@dataclass(frozen=True)
class Case:
    model: str
    label: str
    images: tuple[str, ...]   # the pages of one document, in order
    ground_truth: str
    cer: float          # baseline CER (HF reference, or provisional)
    chrf: float         # baseline chrF
    cer_tol: float
    chrf_tol: float
    flash_attn: bool = False
    provisional: bool = False   # baseline is a llama self-measurement, not an HF ref
    mode: str | None = None     # view mode, "auto" | "gundam" | "base", v1 also "tiny" | "small" | "large"; None = the model's default
    whole_document: bool = False   # the ground truth covers the document from start to end, not one span of a page
    bf16_only: bool = False     # no measure for quantized weights, left out of `engine --quant`
    quant_baseline: dict = field(default_factory=dict)   # e.g. {"q4m": {"cer": ..., "chrf": ...}} in place of `baseline`

    def for_quant(self, quant: str) -> "Case":
        return replace(self, **self.quant_baseline.get(quant, {}))

    @property
    def image(self) -> str:
        return " + ".join(self.images)

    @property
    def cer_max(self) -> float:
        return self.cer + self.cer_tol

    @property
    def chrf_min(self) -> float:
        return self.chrf - self.chrf_tol


def load_cases(path: Path | None = None, known_models: set[str] | None = None) -> list[Case]:
    path = repo_data_file(path or (CASES_DIR / "cases.toml"))
    with open(path, "rb") as f:
        raw = tomllib.load(f)["cases"]
    cases = []
    for c in raw:
        base = c["baseline"]
        tol = c["tol"]
        cases.append(Case(
            model=c["model"],
            label=c["label"],
            images=tuple(c["images"]) if "images" in c else (c["image"],),
            ground_truth=c["ground_truth"],
            cer=base["cer"],
            chrf=base["chrf"],
            cer_tol=tol["cer"],
            chrf_tol=tol["chrf"],
            flash_attn=c.get("flash_attn", False),
            provisional=c.get("provisional", False),
            mode=c.get("mode"),
            whole_document=c.get("whole_document", False),
            bf16_only=c.get("bf16_only", False),
            quant_baseline=c.get("quant_baseline", {}),
        ))
    if known_models is not None:
        unknown = {c.model for c in cases} - known_models
        if unknown:
            raise ValueError(f"cases reference unknown model keys: {sorted(unknown)}")
    return cases
