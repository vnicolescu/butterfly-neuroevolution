"""The CPPN painter of cppn.py, batched on the GPU (two small custom Metal kernels via MLX).

Paints a whole batch of genomes, each with its own view transform, in one call and
returns either the 448 px uint8 pictures (the same picture as cppn.paint, up to float
rounding) or the 224 px tensor SigLIP wants, made in the same steps as the stock
preprocessing:

  stock:  uint8 448 px picture -> PIL bilinear resize to 224 -> x / 255 -> (x - 0.5) / 0.5
  here:   the same uint8 values -> PIL's bilinear 2:1 kernel [1, 3, 3, 1] / 8, horizontal
          pass then vertical pass, each rounded to uint8 as PIL does (the edge rows
          renormalised to / 7) -> x / 255 -> (x - 0.5) / 0.5

SigLIP's preprocessor_config.json: resample 2 (bilinear), rescale 1/255, mean 0.5, std
0.5, 224 x 224 (SiglipImageProcessorPil: a PIL resize on the uint8 picture). The output
is NHWC (B, 224, 224, 3); get_image_features accepts that as is (it only transposes
inputs whose dimension 1 is 3).

A view is a coordinate transform, given per image as a 2x3 affine matrix on the base
grid (X, Y in [-1, 1]); `affine()` builds it from the same arguments as cppn.coords,
so nothing is resampled except the final 2:1 reduction.

One GPU thread paints one pixel through the whole network (weights in registers per
layer), with IEEE-safe math and no fused multiply-add, so it follows NumPy closely.
"""
from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

import cppn

PAINT_PX = 448
OUT_PX = 224
ACT_CODE = {"tanh": 0, "sin": 1, "gauss": 2, "abs": 3, "sigmoid": 4}

_HEADER = """
#pragma METAL fp contract(off)
inline float cppn_act(float v, int k) {
    if (k == 0) return metal::precise::tanh(v);
    if (k == 1) return metal::precise::sin(v);
    if (k == 2) return metal::precise::exp(-v * v) * 2.0f - 1.0f;
    if (k == 3) return metal::precise::fabs(v) - 1.0f;
    return metal::precise::tanh(v * 0.5f);
}
"""

# W: (B, 675) gain-scaled weights in cppn.py's layout; A: (B, 6) affine; ACT: (48,) codes.
_PAINT_SRC = """
    uint gid = thread_position_in_grid.x;
    const uint S = SIZE;
    const uint P = S * S;
    uint b = gid / P;
    uint p = gid - b * P;
    uint row = p / S;
    uint col = p - row * S;
    auto w = W + b * NW;
    auto a = A + b * 6;
    float X = ((float)col + 0.5f) / (float)S * 2.0f - 1.0f;
    float Y = -(((float)row + 0.5f) / (float)S * 2.0f - 1.0f);
    float x1 = a[0] * X; float x2 = a[1] * Y; float x = x1 + x2; x = x + a[2];
    float y1 = a[3] * X; float y2 = a[4] * Y; float y = y1 + y2; y = y + a[5];
    float xx = x * x; float yy = y * y;
    float r = metal::precise::sqrt(xx + yy) / 1.4f;
    float in0[5] = {x, y, r, metal::precise::fabs(x), 1.0f};
    float h[16];
    float z[16];
    // layer 0: 5 inputs (bias is the last input) -> 16
    for (int u = 0; u < 16; u++) {
        float s = 0.0f;
        for (int i = 0; i < 5; i++) { float t = in0[i] * w[i * 16 + u]; s = s + t; }
        z[u] = s;
    }
    for (int u = 0; u < 16; u++) h[u] = cppn_act(z[u], ACT[u]);
    // layers 1, 2: 16 (+ bias row) -> 16
    int off = 80;
    for (int l = 1; l < 3; l++) {
        for (int u = 0; u < 16; u++) {
            float s = 0.0f;
            for (int i = 0; i < 16; i++) { float t = h[i] * w[off + i * 16 + u]; s = s + t; }
            z[u] = s + w[off + 256 + u];
        }
        for (int u = 0; u < 16; u++) h[u] = cppn_act(z[u], ACT[l * 16 + u]);
        off += 272;
    }
    // output layer: 16 (+ bias row) -> 3, then a sigmoid to 0..255
    for (int c = 0; c < 3; c++) {
        float s = 0.0f;
        for (int i = 0; i < 16; i++) { float t = h[i] * w[off + i * 3 + c]; s = s + t; }
        s = s + w[off + 48 + c];
        float rgb = 0.5f + 0.5f * metal::precise::tanh(s * 0.5f);
        out[gid * 3 + c] = (uint8_t)metal::floor(rgb * 255.0f + 0.5f);
    }
"""

# U: (B, 448, 448, 3) uint8 -> (B, 224, 224, 3) float SigLIP input.
_HALVE_SRC = """
    uint gid = thread_position_in_grid.x;
    const int S = SIZE;
    const int O = SIZE / 2;
    uint c = gid % 3;
    uint q = gid / 3;
    int ox = (int)(q % O);
    int oy = (int)((q / O) % O);
    uint b = q / (O * O);
    auto u = U + b * (uint)(S * S * 3);
    const float k[4] = {1.0f, 3.0f, 3.0f, 1.0f};
    float wx = 0.0f; float wy = 0.0f;
    for (int j = 0; j < 4; j++) {
        int xi = 2 * ox - 1 + j; if (xi >= 0 && xi < S) wx += k[j];
        int yi = 2 * oy - 1 + j; if (yi >= 0 && yi < S) wy += k[j];
    }
    float acc = 0.0f;
    for (int jy = 0; jy < 4; jy++) {
        int yi = 2 * oy - 1 + jy;
        if (yi < 0 || yi >= S) continue;
        float hs = 0.0f;   // horizontal pass, rounded to uint8 as PIL does
        for (int jx = 0; jx < 4; jx++) {
            int xi = 2 * ox - 1 + jx;
            if (xi < 0 || xi >= S) continue;
            hs += k[jx] * (float)u[(yi * S + xi) * 3 + c];
        }
        hs = metal::clamp(metal::floor(hs / wx + 0.5f), 0.0f, 255.0f);
        acc += k[jy] * hs;
    }
    float v = metal::clamp(metal::floor(acc / wy + 0.5f), 0.0f, 255.0f);
    out[gid] = (v / 255.0f - 0.5f) / 0.5f;
"""

_paint_kernel = mx.fast.metal_kernel(name="cppn_paint", input_names=["W", "A", "ACT"], output_names=["out"],
                                     source=_PAINT_SRC, header=_HEADER)
_halve_kernel = mx.fast.metal_kernel(name="pil_bilinear_halve", input_names=["U"], output_names=["out"],
                                     source=_HALVE_SRC)


def _gain_vector() -> np.ndarray:
    g, off = np.empty(cppn.N_WEIGHTS, np.float32), 0
    for li, (fan, units) in enumerate(cppn.SHAPES):
        g[off: off + fan * units] = np.float32(cppn.GAINS[li] / np.sqrt(fan))
        off += fan * units
    return g


GAIN = _gain_vector()
assert cppn.SHAPES == [(5, 16), (17, 16), (17, 16), (17, 3)], "the Metal kernel hard-codes this topology"


def affine(rot_deg: float = 0.0, scale: float = 1.0, offset=(0.0, 0.0), mirror: bool = False) -> np.ndarray:
    """(6,) = rows of the 2x3 matrix M with (x, y) = M @ (X, Y, 1): the transform cppn.coords applies."""
    k = scale * cppn.IN_GAIN
    m = -1.0 if mirror else 1.0
    c, s = 1.0, 0.0
    if rot_deg:  # float32 cos/sin as cppn.coords uses; times k stays exact (k is a power of two or scale * 2)
        a = math.radians(rot_deg)
        c, s = float(np.float32(math.cos(a))), float(np.float32(math.sin(a)))
    return np.array([c * m * k, -s * k, offset[0] * cppn.IN_GAIN,
                     s * m * k, c * k, offset[1] * cppn.IN_GAIN], dtype=np.float32)


def view_affines(seed: int) -> dict[str, np.ndarray]:
    """The reference and the three views of cppn.views for a candidate's view seed."""
    p = cppn.view_plan(seed)
    return {"reference": affine(),
            "rotation": affine(rot_deg=p["rotation_deg"]),
            "zoom_out": affine(scale=p["zoom_out_scale"], offset=p["zoom_out_offset"]),
            "mirror_zoom": affine(scale=p["mirror_zoom_scale"], mirror=True)}


class Painter:
    """Batched painter for one run (the activations are fixed by the run seed)."""

    def __init__(self, acts: list[list[str]], chunk: int = 96):
        self.chunk = chunk
        self.act = mx.array(np.array([ACT_CODE[n] for layer in acts for n in layer], dtype=np.int32))

    def _u8(self, genomes, affines, size: int) -> mx.array:
        g = np.asarray(genomes, dtype=np.float32).reshape(-1, cppn.N_WEIGHTS) * GAIN
        a = np.asarray(affines, dtype=np.float32).reshape(-1, 6)
        n = len(g)
        assert len(a) == n, (len(a), n)
        return _paint_kernel(inputs=[mx.array(g), mx.array(a), self.act],
                             template=[("SIZE", size), ("NW", cppn.N_WEIGHTS)],
                             grid=(n * size * size, 1, 1), threadgroup=(256, 1, 1),
                             output_shapes=[(n, size, size, 3)], output_dtypes=[mx.uint8])[0]

    @staticmethod
    def to_siglip(u8: mx.array) -> mx.array:
        """(B, 448, 448, 3) uint8 -> (B, 224, 224, 3) SigLIP input."""
        n, s = u8.shape[0], u8.shape[1]
        return _halve_kernel(inputs=[u8], template=[("SIZE", s)], grid=(n * (s // 2) ** 2 * 3, 1, 1),
                             threadgroup=(256, 1, 1), output_shapes=[(n, s // 2, s // 2, 3)],
                             output_dtypes=[mx.float32])[0]

    def paint(self, genomes, affines, size: int = PAINT_PX) -> np.ndarray:
        """(B, size, size, 3) uint8 pictures, the same as cppn.paint."""
        out = []
        for i in range(0, len(genomes), self.chunk):
            out.append(np.array(self._u8(genomes[i: i + self.chunk], affines[i: i + self.chunk], size)))
        return np.concatenate(out, 0)

    def siglip_batch(self, genomes, affines) -> mx.array:
        """(B, 224, 224, 3) SigLIP input, painted at 448 px and reduced on the GPU, evaluated."""
        out = []
        for i in range(0, len(genomes), self.chunk):
            t = self.to_siglip(self._u8(genomes[i: i + self.chunk], affines[i: i + self.chunk], PAINT_PX))
            mx.eval(t)
            out.append(t)
        return mx.concatenate(out, 0) if len(out) > 1 else out[0]
