"""OCR scoring — the single source of truth for CER/chrF, so llama.cpp and HF
outputs are scored identically.

Ported verbatim from the llama.cpp in-repo test
(tools/mtmd/tests/test-deepseek-ocr.py): NFC-normalize + whitespace-collapse,
fuzzy local alignment of the OCR span against the ground truth, then CER (jiwer)
and chrF (sacrebleu). Third-party libs are imported lazily so importing this
module (and the CLI) stays cheap and torch-free.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Matches <|ref|>..<|/ref|> and <|det|>..<|/det|> grounding spans (Unlimited-OCR).
# The backreference ties the close tag to the open tag; DOTALL so it spans newlines.
GROUNDING_TAG_RE = re.compile(r"<\|(ref|det)\|>.*?<\|/\1\|>", re.DOTALL)


@dataclass(frozen=True)
class Score:
    cer: float
    chrf: float
    aligned: str = ""   # the OCR span that was scored (normalized)


def strip_grounding(text: str) -> str:
    """Drop <|ref|>..<|/ref|> / <|det|>..<|/det|> markup, matching the cleaned
    result.md the HF reference scores against."""
    return GROUNDING_TAG_RE.sub("", text)


def normalize_text(text: str) -> str:
    """NFC-normalize and collapse whitespace, so line-wrap and spacing don't
    count as CER errors."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def locally_align(expected: str, ocr_out: str) -> str:
    """Return the span of `ocr_out` that best matches `expected`.

    The ground truth covers part of the article body while the OCR output may
    cover the whole page; fuzzy partial-ratio matching picks out the body span so
    unrelated text doesn't disturb CER / chrF.
    """
    from rapidfuzz import fuzz
    alignment = fuzz.partial_ratio_alignment(expected, ocr_out)
    if alignment is None or alignment.dest_end <= alignment.dest_start:
        return ocr_out
    return ocr_out[alignment.dest_start:alignment.dest_end]


def align_ends(expected: str, ocr_out: str, anchor: int = 200) -> str:
    """Return `ocr_out` from where `expected` starts to where it ends.

    For a ground truth of a whole document. The output between its two ends may be longer than
    the ground truth (page numbers, picture links, text inside figures); `locally_align`'s window
    of the ground truth's length would cut that surplus off the end of the document.
    """
    from rapidfuzz import fuzz
    if len(expected) <= 2 * anchor:
        return locally_align(expected, ocr_out)
    head = fuzz.partial_ratio_alignment(expected[:anchor], ocr_out)
    tail = fuzz.partial_ratio_alignment(expected[-anchor:], ocr_out)
    if head is None or tail is None or tail.dest_end <= head.dest_start:
        return ocr_out
    return ocr_out[head.dest_start:tail.dest_end]


def compute_cer(expected: str, ocr_out: str) -> float:
    """Character Error Rate (lower is better; 0 = perfect)."""
    import jiwer
    return jiwer.cer(expected, ocr_out)


def compute_chrf(expected: str, ocr_out: str) -> float:
    """chrF on 0-100 (higher is better)."""
    from sacrebleu.metrics import CHRF
    return CHRF().sentence_score(ocr_out, [expected]).score


def convert_raw(raw_ocr: str, fmt: str | None) -> str:
    """The model's raw output as its authors convert it for their own evaluation."""
    if fmt is None:
        return raw_ocr
    if fmt == "unlimited-ocr-2":
        from .vendor.process_unlimitedOCR2 import convert
        return convert(raw_ocr)
    raise ValueError(f"unknown output format {fmt!r}")


def score(raw_ocr: str, ground_truth: str, *, strip_grounding_markup: bool = False,
          convert: str | None = None, whole_document: bool = False) -> Score:
    """Full pipeline: optional conversion and grounding-strip -> normalize both -> align
    the OCR span -> CER + chrF. Used identically for llama, engine and HF outputs."""
    raw_ocr = convert_raw(raw_ocr, convert)
    if strip_grounding_markup:   # Unlimited-OCR's page markers go too
        raw_ocr = strip_grounding(raw_ocr).replace("<PAGE>", "\n")
    expected = normalize_text(ground_truth)
    ocr = normalize_text(raw_ocr)
    aligned = align_ends(expected, ocr) if whole_document else locally_align(expected, ocr)
    return Score(cer=compute_cer(expected, aligned), chrf=compute_chrf(expected, aligned),
                 aligned=aligned)
