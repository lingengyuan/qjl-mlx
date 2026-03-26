"""
TurboQuant MLX reference backend.

Two modes matching the paper's two variants (arXiv:2504.19874):

  mode="mse"  → TURBOQUANTmse (Algorithm 1): all bits to PolarQuant.
  mode="prod" → TURBOQUANTprod (Algorithm 2): PolarQuant (b-1 bits) +
                QJL residual (1 bit) with an independent random rotation.

Fixed codebooks are generated from NumPy tables at initialization time.
Rotation initialization, angle bucketization, decode, and scoring run
through MLX.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Union

import mlx.core as mx
import numpy as np


PolarCodebook = Literal["analytic", "uniform"]
TurboMode = Literal["mse", "prod"]


@dataclass(frozen=True)
class PolarCompressedMLX:
    angle_codes: object
    norms: object


@dataclass(frozen=True)
class TurboCompressedMSEMLX:
    """TURBOQUANTmse: pure PolarQuant, no residual (Algorithm 1)."""
    polar: PolarCompressedMLX


@dataclass(frozen=True)
class TurboCompressedProdMLX:
    """TURBOQUANTprod: PolarQuant + independent QJL residual (Algorithm 2)."""
    polar: PolarCompressedMLX
    qjl_signs: object   # sign(S_qjl @ residual), shape (N, padded_dim)
    gamma: float         # sqrt(π/2) / padded_dim, fixed global constant


TurboCompressedMLX = Union[TurboCompressedMSEMLX, TurboCompressedProdMLX]


class TurboQuantMLXCompressor:
    def __init__(
        self,
        dim: int,
        total_bits: int = 3,
        mode: TurboMode = "mse",
        seed: int = 42,
        polar_codebook: PolarCodebook = "analytic",
        rotation_matrix: np.ndarray | None = None,
        qjl_rotation_matrix: np.ndarray | None = None,
        codebook_grid_size: int = 20001,
    ):
        if total_bits < 2:
            raise ValueError(f"total_bits must be >= 2, got {total_bits}")

        self.dim = dim
        self.padded_dim = 1 << (max(1, dim) - 1).bit_length()
        self.total_bits = total_bits
        self.mode = mode
        self.seed = seed
        self.polar_codebook = polar_codebook
        self.codebook_grid_size = codebook_grid_size

        polar_angle_bits = total_bits if mode == "mse" else total_bits - 1
        self.angle_bits = polar_angle_bits
        self.n_bins = 2 ** self.angle_bits
        self.level_sizes = self._compute_level_sizes(self.padded_dim)
        self.total_angles = sum(self.level_sizes)

        if rotation_matrix is None:
            self.S = self._build_rotation_matrix(dim, seed)
        else:
            rotation_matrix = np.asarray(rotation_matrix, dtype=np.float32)
            self.S = mx.array(rotation_matrix)

        self.S_T = mx.transpose(self.S, (1, 0))
        self.angle_boundaries, self.angle_centers = self._build_angle_codebooks()

        if mode == "prod":
            if qjl_rotation_matrix is not None:
                self.S_qjl = mx.array(np.asarray(qjl_rotation_matrix, dtype=np.float32))
            else:
                self.S_qjl = self._build_rotation_matrix(self.padded_dim, seed + 1)
            self.S_qjl_T = mx.transpose(self.S_qjl, (1, 0))
            self.gamma = float(np.sqrt(np.pi / 2)) / self.padded_dim

    @staticmethod
    def _compute_level_sizes(padded_dim: int) -> tuple[int, ...]:
        sizes = []
        current = padded_dim
        while current > 1:
            current //= 2
            sizes.append(current)
        return tuple(sizes)

    def _build_angle_codebooks(self) -> tuple[list[object], list[object]]:
        boundaries = []
        centers = []
        for level in range(1, len(self.level_sizes) + 1):
            if self.polar_codebook == "analytic" and level > 1:
                level_boundaries, level_centers = self._build_analytic_level_codebook(level)
            else:
                level_boundaries, level_centers = self._build_uniform_level_codebook(level)
            boundaries.append(mx.array(level_boundaries.astype(np.float32, copy=False)))
            centers.append(mx.array(level_centers.astype(np.float32, copy=False)))
        return boundaries, centers

    def _build_uniform_level_codebook(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        upper = 2 * math.pi if level == 1 else math.pi / 2
        boundaries = np.linspace(0.0, upper, self.n_bins + 1, dtype=np.float32)
        centers = ((boundaries[:-1] + boundaries[1:]) / 2).astype(np.float32, copy=False)
        return boundaries, centers

    def _build_analytic_level_codebook(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Build angle codebook using Lloyd-Max optimization over the analytic
        per-level angle density from PolarQuant (arXiv:2502.02617, Section 3).
        """
        grid = np.linspace(0.0, math.pi / 2, self.codebook_grid_size, dtype=np.float64)
        delta = grid[1] - grid[0]
        power = (2 ** (level - 1)) - 1
        pdf = np.sin(2 * grid) ** power
        pdf_norm = pdf / (np.trapezoid(pdf, grid) + 1e-30)

        # Initialize: equal-quantile as Lloyd-Max starting point
        cdf = np.concatenate([[0.0], np.cumsum((pdf_norm[1:] + pdf_norm[:-1]) * 0.5 * delta)])
        cdf /= cdf[-1]
        boundaries = np.interp(np.linspace(0.0, 1.0, self.n_bins + 1), cdf, grid)

        # Lloyd-Max iteration
        centers = np.zeros(self.n_bins, dtype=np.float64)
        for _ in range(100):
            for i in range(self.n_bins):
                mask = (grid >= boundaries[i]) & (grid <= boundaries[i + 1])
                denom = np.trapezoid(pdf_norm[mask], grid[mask])
                numer = np.trapezoid(grid[mask] * pdf_norm[mask], grid[mask])
                centers[i] = numer / denom if denom > 1e-30 else (boundaries[i] + boundaries[i + 1]) / 2

            new_boundaries = np.empty_like(boundaries)
            new_boundaries[0] = 0.0
            new_boundaries[-1] = math.pi / 2
            new_boundaries[1:-1] = (centers[:-1] + centers[1:]) / 2

            if np.max(np.abs(new_boundaries - boundaries)) < 1e-9:
                break
            boundaries = new_boundaries

        return boundaries.astype(np.float32), centers.astype(np.float32)

    def _pad(self, embeddings):
        if embeddings.shape[1] == self.padded_dim:
            return embeddings
        return mx.pad(embeddings, ((0, 0), (0, self.padded_dim - embeddings.shape[1])))

    def _rotate(self, embeddings):
        return self._pad(embeddings @ self.S_T)

    def rotate_query(self, query):
        if len(query.shape) == 1:
            query = mx.reshape(query, (1, query.shape[0]))
            rotated = self._pad(query @ self.S_T)
            return mx.reshape(rotated, (rotated.shape[1],))
        return self._pad(query @ self.S_T)

    def _quantize_angles(self, angles, level: int):
        boundaries = self.angle_boundaries[level - 1]
        comparisons = mx.expand_dims(angles, -1) >= boundaries[1:-1]
        return mx.sum(comparisons, axis=-1).astype(mx.uint8)

    def _dequantize_angles(self, angle_codes, level: int):
        centers = self.angle_centers[level - 1]
        return mx.take(centers, angle_codes.astype(mx.int32))

    @staticmethod
    def _to_signs(tensor):
        signs = mx.sign(tensor)
        return mx.where(signs == 0, mx.array(1.0, dtype=signs.dtype), signs)

    def _compress_polar(self, embeddings):
        """Run the PolarQuant compression pipeline, return (polar, rotated)."""
        rotated = self._rotate(embeddings)
        current = rotated
        angle_codes = []

        for level, level_size in enumerate(self.level_sizes, start=1):
            pairs = mx.reshape(current, (current.shape[0], level_size, 2))
            radii = mx.sqrt(mx.sum(pairs * pairs, axis=2))
            angles = mx.arctan2(pairs[:, :, 1], pairs[:, :, 0])
            if level == 1:
                angles = mx.where(angles < 0, angles + (2 * math.pi), angles)
            angle_codes.append(mx.reshape(self._quantize_angles(angles, level), (current.shape[0], -1)))
            current = radii

        polar = PolarCompressedMLX(
            angle_codes=mx.concatenate(angle_codes, axis=1),
            norms=mx.reshape(current, (current.shape[0],)),
        )
        return polar, rotated

    def compress(self, embeddings) -> TurboCompressedMLX:
        polar, rotated = self._compress_polar(embeddings)

        if self.mode == "mse":
            compressed = TurboCompressedMSEMLX(polar=polar)
            mx.eval(compressed.polar.angle_codes, compressed.polar.norms)
            return compressed

        # mode == "prod": PolarQuant + independent QJL residual
        polar_reconstruction = self.decode_rotated_polar(polar)
        residual = rotated - polar_reconstruction
        residual_qjl = residual @ self.S_qjl_T
        qjl_signs = self._to_signs(residual_qjl)

        compressed = TurboCompressedProdMLX(
            polar=polar,
            qjl_signs=qjl_signs,
            gamma=self.gamma,
        )
        mx.eval(
            compressed.polar.angle_codes,
            compressed.polar.norms,
            compressed.qjl_signs,
        )
        return compressed

    def decode_rotated_polar(self, polar: PolarCompressedMLX):
        current = mx.reshape(polar.norms, (polar.norms.shape[0], 1))
        offset = self.total_angles

        for level_index in reversed(range(len(self.level_sizes))):
            level = level_index + 1
            level_size = self.level_sizes[level_index]
            offset -= level_size
            codes = polar.angle_codes[:, offset:offset + level_size]
            angles = self._dequantize_angles(codes, level)
            current = mx.reshape(
                mx.stack([current * mx.cos(angles), current * mx.sin(angles)], axis=-1),
                (codes.shape[0], level_size * 2),
            )

        return current[:, :self.padded_dim]

    def _decoded_residual(self, compressed: TurboCompressedProdMLX):
        return compressed.gamma * (compressed.qjl_signs @ self.S_qjl)

    def decode_rotated(self, compressed: TurboCompressedMLX):
        if isinstance(compressed, TurboCompressedMSEMLX):
            return self.decode_rotated_polar(compressed.polar)
        return self.decode_rotated_polar(compressed.polar) + self._decoded_residual(compressed)

    def decode(self, compressed: TurboCompressedMLX):
        rotated = self.decode_rotated(compressed)[:, :self.dim]
        return rotated @ self.S

    def score_rotated_query(self, rotated_query, compressed: TurboCompressedMLX):
        polar_scores = self.decode_rotated_polar(compressed.polar) @ rotated_query
        if isinstance(compressed, TurboCompressedMSEMLX):
            return polar_scores
        # prod: polar + QJL asymmetric estimator
        q_qjl = rotated_query @ self.S_qjl_T
        qjl_scores = compressed.qjl_signs @ q_qjl
        return polar_scores + qjl_scores * compressed.gamma

    def inner_product(self, query, compressed: TurboCompressedMLX):
        return self.score_rotated_query(self.rotate_query(query), compressed)

    def theoretical_bits_per_dim(self) -> float:
        polar_bits = (self.total_angles * self.angle_bits + 32) / self.dim
        if self.mode == "mse":
            return polar_bits
        # prod: polar bits + 1 QJL sign bit per padded dimension
        correction_bits = self.padded_dim / self.dim
        return polar_bits + correction_bits

    @staticmethod
    def _build_rotation_matrix(dim: int, seed: int):
        """
        Build random orthogonal matrix using MLX.

        NOTE: mlx.linalg.qr is not available on the default GPU device in
        current MLX versions (0.x as of 2026-03). Forced to run on CPU.
        On Apple Silicon (unified memory), this involves no data copy.
        Track: https://github.com/ml-explore/mlx/issues

        Observed orthogonality max abs error: ~1.67e-6 (< 1e-4 tolerance).
        """
        original_device = mx.default_device()
        rng = np.random.default_rng(seed)
        sample = rng.standard_normal((dim, dim), dtype=np.float32)

        try:
            mx.set_default_device(mx.cpu)
            q, _ = mx.linalg.qr(mx.array(sample))
            mx.eval(q)
        finally:
            mx.set_default_device(original_device)

        return q
