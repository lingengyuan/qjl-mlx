"""
TurboQuant MLX reference backend.

This backend mirrors the PyTorch TurboQuant reference closely enough to compare
quality and scores on Apple Silicon. Fixed codebooks are still generated from
NumPy tables at initialization time, while rotation initialization, angle
bucketization, decode, and scoring run through MLX.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np


PolarCodebook = Literal["analytic", "uniform"]
ResidualScaleMode = Literal["rms", "mean_abs"]


@dataclass(frozen=True)
class PolarCompressedMLX:
    angle_codes: object
    norms: object


@dataclass(frozen=True)
class TurboCompressedMLX:
    polar: PolarCompressedMLX
    residual_signs: object
    residual_scale: object
    residual_scale_mode: ResidualScaleMode


class TurboQuantMLXCompressor:
    def __init__(
        self,
        dim: int,
        total_bits: int = 3,
        seed: int = 42,
        polar_codebook: PolarCodebook = "analytic",
        residual_scale_mode: ResidualScaleMode = "rms",
        rotation_matrix: np.ndarray | None = None,
        codebook_grid_size: int = 20001,
    ):
        if total_bits < 2:
            raise ValueError(f"total_bits must be >= 2, got {total_bits}")

        self.dim = dim
        self.padded_dim = 1 << (max(1, dim) - 1).bit_length()
        self.total_bits = total_bits
        self.angle_bits = total_bits - 1
        self.n_bins = 2 ** self.angle_bits
        self.seed = seed
        self.polar_codebook = polar_codebook
        self.residual_scale_mode = residual_scale_mode
        self.codebook_grid_size = codebook_grid_size
        self.level_sizes = self._compute_level_sizes(self.padded_dim)
        self.total_angles = sum(self.level_sizes)

        if rotation_matrix is None:
            self.S = self._build_rotation_matrix(dim, seed)
        else:
            rotation_matrix = np.asarray(rotation_matrix, dtype=np.float32)
            self.S = mx.array(rotation_matrix)

        self.S_T = mx.transpose(self.S, (1, 0))
        self.angle_boundaries, self.angle_centers = self._build_angle_codebooks()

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
        grid = np.linspace(0.0, math.pi / 2, self.codebook_grid_size, dtype=np.float64)
        power = (2 ** (level - 1)) - 1
        pdf = np.sin(2 * grid) ** power
        delta = grid[1] - grid[0]
        cdf = np.concatenate([[0.0], np.cumsum((pdf[1:] + pdf[:-1]) * 0.5 * delta)])
        cdf /= cdf[-1]

        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        mid_quantiles = (np.arange(self.n_bins) + 0.5) / self.n_bins
        boundaries = np.interp(quantiles, cdf, grid).astype(np.float32, copy=False)
        centers = np.interp(mid_quantiles, cdf, grid).astype(np.float32, copy=False)
        return boundaries, centers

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

    def _residual_scale(self, residual_rotated):
        if self.residual_scale_mode == "rms":
            return mx.sqrt(mx.mean(residual_rotated * residual_rotated, axis=1))
        if self.residual_scale_mode == "mean_abs":
            return mx.mean(mx.abs(residual_rotated), axis=1)
        raise ValueError(f"Unsupported residual_scale_mode: {self.residual_scale_mode}")

    def compress(self, embeddings) -> TurboCompressedMLX:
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
        polar_reconstruction = self.decode_rotated_polar(polar)
        residual_rotated = rotated - polar_reconstruction
        compressed = TurboCompressedMLX(
            polar=polar,
            residual_signs=self._to_signs(residual_rotated),
            residual_scale=self._residual_scale(residual_rotated),
            residual_scale_mode=self.residual_scale_mode,
        )
        mx.eval(
            compressed.polar.angle_codes,
            compressed.polar.norms,
            compressed.residual_signs,
            compressed.residual_scale,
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

    def _decoded_residual(self, compressed: TurboCompressedMLX):
        return compressed.residual_signs * mx.reshape(compressed.residual_scale, (-1, 1))

    def decode_rotated(self, compressed: TurboCompressedMLX):
        return self.decode_rotated_polar(compressed.polar) + self._decoded_residual(compressed)

    def decode(self, compressed: TurboCompressedMLX):
        rotated = self.decode_rotated(compressed)[:, :self.dim]
        return rotated @ self.S

    def score_rotated_query(self, rotated_query, compressed: TurboCompressedMLX):
        polar_scores = self.decode_rotated_polar(compressed.polar) @ rotated_query
        residual_scores = self._decoded_residual(compressed) @ rotated_query
        return polar_scores + residual_scores

    def inner_product(self, query, compressed: TurboCompressedMLX):
        return self.score_rotated_query(self.rotate_query(query), compressed)

    def theoretical_bits_per_dim(self, residual_scale_bits: int = 32) -> float:
        polar_bits = (self.total_angles * self.angle_bits + 32) / self.dim
        correction_bits = (self.padded_dim + residual_scale_bits) / self.dim
        return polar_bits + correction_bits
    @staticmethod
    def _build_rotation_matrix(dim: int, seed: int):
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
