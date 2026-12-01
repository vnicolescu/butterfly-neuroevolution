"""The fast judge: SigLIP 2 (base, patch 16, 224 px) image-text embeddings, on MLX.

The target phrase and the contrast phrases are embedded once, through the stock
processor (the same tokenisation and padding `mlx_embeddings.generate` uses). Each
image is embedded from a tensor made on the GPU by cppn_mlx (no PIL in the hot path).
The score of an image against a phrase is the cosine of the L2-normalised embeddings.

  cos_target = cos(image, target)
  contrast   = cos_target - max over contrast phrases of cos(image, phrase)

A contrast phrase that correlates with the target (a moth, a flower) pulls the
contrast down for images that are merely target-like; that is intended: a candidate
must look more like the target than like any of them.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

MODEL = "google/siglip2-base-patch16-224"
DEFAULT_CONTRAST = ["a flower", "a teapot", "a moth", "a bird", "a face", "an abstract pattern",
                    "a colourful gradient", "a blurry image"]


def _norm(x: mx.array) -> mx.array:
    return x / mx.linalg.norm(x, axis=-1, keepdims=True)


class SiglipJudge:
    name = "siglip2-base-patch16-224 / cosine contrast"

    def __init__(self, target: str, contrast: list[str] | None = None, model: str = MODEL, batch: int = 192):
        from mlx_embeddings import load

        self.model_name = model
        self.model, self.processor = load(model)
        self.target = target
        self.contrast = list(DEFAULT_CONTRAST if contrast is None else contrast)
        self.phrases = [target] + self.contrast
        self.batch = batch
        self.text = self._text_embeds(self.phrases)  # (K, D), normalised

    def _text_embeds(self, texts: list[str]) -> mx.array:
        """Through the stock path (processor padding='max_length'), with one blank image."""
        from mlx_embeddings import generate
        from PIL import Image

        out = generate(self.model, self.processor, texts, images=[Image.new("RGB", (224, 224))])
        t = out.text_embeds
        mx.eval(t)
        return t

    def embed(self, x: mx.array) -> mx.array:
        """(B, 224, 224, 3) SigLIP input -> (B, D) normalised image embeddings."""
        outs = []
        for i in range(0, x.shape[0], self.batch):
            e = _norm(self.model.get_image_features(x[i: i + self.batch]))
            mx.eval(e)
            outs.append(e)
        return mx.concatenate(outs, 0) if len(outs) > 1 else outs[0]

    def cosines(self, x: mx.array) -> np.ndarray:
        """(B, K) cosine of every image against every phrase (column 0 = the target)."""
        return np.array(self.embed(x) @ self.text.T)

    def score(self, x: mx.array) -> tuple[np.ndarray, np.ndarray]:
        """cos_target (B,), contrast (B,)."""
        c = self.cosines(x)
        return self.split(c)

    @staticmethod
    def split(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = c[:, 0]
        return t, (t - c[:, 1:].max(1)) if c.shape[1] > 1 else t

    def stock_cosines(self, images) -> np.ndarray:
        """(B, K) through the stock path: generate(..., images=[PIL]). For verification only."""
        from mlx_embeddings import generate

        out = generate(self.model, self.processor, self.phrases, images=list(images))
        return np.array(out.image_embeds @ out.text_embeds.T)
