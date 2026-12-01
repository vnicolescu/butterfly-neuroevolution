"""Judges: image list -> yes-probability per image.

The real judge (a vision-language model read as P("yes")) goes in QwenJudge.
FakeJudge is a cheap deterministic image statistic for tests and dry runs.
"""
from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image


class Judge:
    name = "base"

    def score(self, images: list[Image.Image], question: str | None = None) -> list[float]:
        """Yes-probability per image for `question` (None = the default murmuration question)."""
        raise NotImplementedError


class FakeJudge(Judge):
    """Rewards one mid-sized, compact dark mass.

    Dark pixels = luminance below a threshold the sky never reaches; the bottom
    horizon band is ignored. Score = closeness of dark-pixel coverage to ~1.2% of
    the frame times closeness of their spatial spread to ~0.08 of the frame side.
    """
    name = "fake"
    target_cover = 0.012
    target_spread = 0.08

    def _one(self, img: Image.Image) -> float:
        a = np.asarray(img.convert("L"), dtype=np.float32)
        h = a.shape[0]
        a = a[: int(h * 0.94)]
        dark = a < 45.0
        cover = float(dark.mean())
        if cover <= 0.0:
            return 0.0
        ys, xs = np.nonzero(dark)
        spread = float(np.sqrt((xs.var() + ys.var()) / 2.0)) / a.shape[1]
        s_cover = np.exp(-(np.log(cover / self.target_cover) / 1.0) ** 2)
        s_spread = np.exp(-((spread - self.target_spread) / 0.04) ** 2)
        return float(np.clip(s_cover * s_spread, 0.0, 1.0))

    def _question(self, img: Image.Image, question: str) -> float:
        """A fixed random linear read of a 12x12 luminance + colour image, seeded by the question text.
        Smooth in the image, so evolution can climb it; different questions give different numbers."""
        h = int.from_bytes(hashlib.sha256(question.encode()).digest()[:8], "little")
        w = np.random.default_rng(h).normal(0.0, 1.0, 12 * 12 + 3)
        small = np.asarray(img.convert("RGB").resize((12, 12), Image.BILINEAR), dtype=np.float32) / 255.0
        lum = small.mean(-1).reshape(-1)
        feat = np.concatenate([(lum - lum.mean()) * 4.0, (small.reshape(-1, 3).mean(0) - 0.5) * 6.0])
        z = float(feat @ w) / np.sqrt(len(w)) - 1.0
        return float(1.0 / (1.0 + np.exp(-z)))

    def score(self, images, question=None):
        if question is None:
            return [self._one(im) for im in images]
        return [self._question(im, question) for im in images]


def QwenJudge(*args, **kwargs):
    """The real judge lives in qwen_judge.py (imported lazily: it loads 20 GB)."""
    from qwen_judge import QwenJudge as _Q
    return _Q(*args, **kwargs)


def make_judge(name: str) -> Judge:
    if name == "fake":
        return FakeJudge()
    if name == "qwen":
        return QwenJudge()
    raise ValueError(f"unknown judge {name!r}")
