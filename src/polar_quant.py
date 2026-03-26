"""
PolarQuant compressor - PyTorch reference (Phase 2)

This module implements the recursive polar transformation described in
PolarQuant (arXiv:2502.02617) using a shared random rotation followed by
fixed angle codebooks.

⚠️  This is a Phase 2 reference implementation:
    - it focuses on correctness and validation
    - it is not yet a kernel-optimized production path
    - it is the PolarQuant half of TurboQuant, not TurboQuant itself
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F


PolarCodebook = Literal["analytic", "uniform"]


@dataclass(frozen=True)
class PolarCompressed:
    angle_codes: torch.Tensor
    norms: torch.Tensor

    @property
    def n_angles(self) -> int:
        return int(self.angle_codes.shape[1])


class PolarQuantCompressor:
    """
    PolarQuant vector compressor.

    Core idea:
      1. apply a shared random orthogonal rotation
      2. recursively transform rotated coordinates into polar angles + a radius
      3. quantize the angles using fixed codebooks
      4. reconstruct approximately for scoring

    The paper's analysis shows that:
      - level 1 angles are uniform on [0, 2π)
      - deeper levels lie in [0, π/2] with analytic, concentrated densities
    """

    def __init__(
        self,
        dim: int,
        angle_bits: int = 2,
        device: str = "cpu",
        seed: int = 42,
        codebook: PolarCodebook = "analytic",
        codebook_grid_size: int = 20001,
    ):
        if angle_bits < 1 or angle_bits > 8:
            raise ValueError(f"angle_bits must be in [1, 8], got {angle_bits}")

        self.dim = dim
        self.padded_dim = 1 << (max(1, dim) - 1).bit_length()
        self.angle_bits = angle_bits
        self.n_bins = 2 ** angle_bits
        self.device = device
        self.seed = seed
        self.codebook = codebook
        self.codebook_grid_size = codebook_grid_size
        self.level_sizes = self._compute_level_sizes(self.padded_dim)
        self.total_angles = sum(self.level_sizes)

        torch.manual_seed(seed)
        S = torch.randn(dim, dim)
        Q, _ = torch.linalg.qr(S)
        self.S = Q.to(device)
        self.angle_boundaries, self.angle_centers = self._build_angle_codebooks()

    @staticmethod
    def _compute_level_sizes(padded_dim: int) -> tuple[int, ...]:
        sizes = []
        current = padded_dim
        while current > 1:
            current //= 2
            sizes.append(current)
        return tuple(sizes)

    def _build_angle_codebooks(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        boundaries = []
        centers = []
        for level in range(1, len(self.level_sizes) + 1):
            if self.codebook == "analytic" and level > 1:
                level_boundaries, level_centers = self._build_analytic_level_codebook(level)
            else:
                level_boundaries, level_centers = self._build_uniform_level_codebook(level)
            boundaries.append(level_boundaries)
            centers.append(level_centers)
        return boundaries, centers

    def _build_uniform_level_codebook(self, level: int) -> tuple[torch.Tensor, torch.Tensor]:
        upper = 2 * math.pi if level == 1 else math.pi / 2
        boundaries = torch.linspace(0.0, upper, self.n_bins + 1, dtype=torch.float32)
        centers = (boundaries[:-1] + boundaries[1:]) / 2
        return boundaries, centers

    def _build_analytic_level_codebook(self, level: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build angle codebook using Lloyd-Max optimization over the analytic
        per-level angle density from PolarQuant (arXiv:2502.02617, Section 3).

        Angle distribution:
          Level 1:    uniform on [0, 2π)
          Level k>1:  proportional to sin(2θ)^(2^(k-1) - 1) on [0, π/2]

        Lloyd-Max finds MSE-optimal boundaries and centroids, strictly better
        than equal-quantile partitioning.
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
            # Step 1: update centers (pdf-weighted centroid per bin)
            for i in range(self.n_bins):
                mask = (grid >= boundaries[i]) & (grid <= boundaries[i + 1])
                denom = np.trapezoid(pdf_norm[mask], grid[mask])
                numer = np.trapezoid(grid[mask] * pdf_norm[mask], grid[mask])
                centers[i] = numer / denom if denom > 1e-30 else (boundaries[i] + boundaries[i + 1]) / 2

            # Step 2: update boundaries (midpoint of adjacent centroids)
            new_boundaries = np.empty_like(boundaries)
            new_boundaries[0] = 0.0
            new_boundaries[-1] = math.pi / 2
            new_boundaries[1:-1] = (centers[:-1] + centers[1:]) / 2

            if np.max(np.abs(new_boundaries - boundaries)) < 1e-9:
                break
            boundaries = new_boundaries

        return (
            torch.tensor(boundaries, dtype=torch.float32),
            torch.tensor(centers, dtype=torch.float32),
        )

    def _pad(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.shape[1] == self.padded_dim:
            return embeddings
        return F.pad(embeddings, (0, self.padded_dim - embeddings.shape[1]))

    def _rotate(self, embeddings: torch.Tensor) -> torch.Tensor:
        rotated = embeddings.to(self.device) @ self.S.T
        return self._pad(rotated)

    def rotate_query(self, query: torch.Tensor) -> torch.Tensor:
        q = query.to(self.device) @ self.S.T
        return self._pad(q.unsqueeze(0)).squeeze(0)

    def _quantize_angles(self, angles: torch.Tensor, level: int) -> torch.Tensor:
        boundaries = self.angle_boundaries[level - 1].to(device=angles.device, dtype=angles.dtype)
        inner_boundaries = boundaries[1:-1]
        if inner_boundaries.numel() == 0:
            return torch.zeros_like(angles, dtype=torch.uint8)
        codes = (angles.unsqueeze(-1) >= inner_boundaries).sum(dim=-1)
        return codes.to(torch.uint8)

    def _dequantize_angles(self, angle_codes: torch.Tensor, level: int) -> torch.Tensor:
        centers = self.angle_centers[level - 1].to(device=angle_codes.device, dtype=self.S.dtype)
        return centers[angle_codes.long()]

    def compress(self, embeddings: torch.Tensor) -> PolarCompressed:
        rotated = self._rotate(embeddings)
        current = rotated
        angle_codes = []

        for level, level_size in enumerate(self.level_sizes, start=1):
            pairs = current.view(current.shape[0], level_size, 2)
            radii = torch.linalg.vector_norm(pairs, dim=2)
            angles = torch.atan2(pairs[..., 1], pairs[..., 0])
            if level == 1:
                angles = torch.remainder(angles, 2 * math.pi)

            angle_codes.append(self._quantize_angles(angles, level).reshape(current.shape[0], -1))
            current = radii

        return PolarCompressed(
            angle_codes=torch.cat(angle_codes, dim=1),
            norms=current.squeeze(1),
        )

    def decode_rotated(self, compressed: PolarCompressed) -> torch.Tensor:
        current = compressed.norms.to(self.device).unsqueeze(1)
        offset = self.total_angles

        for level_index in reversed(range(len(self.level_sizes))):
            level = level_index + 1
            level_size = self.level_sizes[level_index]
            offset -= level_size
            codes = compressed.angle_codes[:, offset:offset + level_size].to(self.device)
            angles = self._dequantize_angles(codes, level)
            current = torch.stack(
                [current * torch.cos(angles), current * torch.sin(angles)],
                dim=-1,
            ).reshape(codes.shape[0], level_size * 2)

        return current[:, :self.padded_dim]

    def decode(self, compressed: PolarCompressed) -> torch.Tensor:
        rotated = self.decode_rotated(compressed)[:, :self.dim]
        return rotated @ self.S

    def score_rotated_query(self, rotated_query: torch.Tensor, compressed: PolarCompressed) -> torch.Tensor:
        """
        Reference scoring: DECODE full vector, then DOT PRODUCT.

        ⚠️  PERFORMANCE NOTE — this is ~40-200x slower than dense scan:
          Reference path:  decode full vector → dot product
          Paper fast path: pre-rotate query once → table lookup + dot (no decode)
          Speedup source:  https://arxiv.org/abs/2504.19874, Section 4

        ⚠️  ROPE INCOMPATIBILITY NOTE:
          The paper's "pre-rotate queries" approach does NOT work when keys have
          RoPE positional embeddings, because the TurboQuant rotation (Π) and
          RoPE rotation do not commute (Π·RoPE ≠ RoPE·Π).
          Confirmed by TheTom: https://github.com/TheTom/turboquant_plus
            "Pre-rotate-queries was abandoned after discovering WHT and RoPE don't commute."
          For LLM KV cache use, rotation must be applied before RoPE, not to queries.

        For the reference implementation (vector retrieval, no RoPE), decode-then-dot
        is correct and sufficient.
        """
        decoded = self.decode_rotated(compressed)
        return decoded @ rotated_query

    def inner_product(self, query: torch.Tensor, compressed: PolarCompressed) -> torch.Tensor:
        rotated_query = self.rotate_query(query)
        return self.score_rotated_query(rotated_query, compressed)

    def theoretical_bits_per_dim(self, norm_bits: int = 32) -> float:
        return (self.total_angles * self.angle_bits + norm_bits) / self.dim

    def pack_codes(self, angle_codes: torch.Tensor) -> torch.Tensor:
        codes = angle_codes.to(dtype=torch.uint8, device="cpu")
        n_rows, count = codes.shape
        total_bits = count * self.angle_bits
        packed = torch.zeros(n_rows, math.ceil(total_bits / 8), dtype=torch.uint8)

        for index in range(count):
            value = codes[:, index]
            bit_base = index * self.angle_bits
            for bit in range(self.angle_bits):
                byte_index = (bit_base + bit) // 8
                shift = 7 - ((bit_base + bit) % 8)
                packed[:, byte_index] |= ((value >> (self.angle_bits - bit - 1)) & 1) << shift

        return packed.to(angle_codes.device)

    def unpack_codes(self, packed: torch.Tensor, count: int) -> torch.Tensor:
        packed_cpu = packed.to(dtype=torch.uint8, device="cpu")
        unpacked = torch.zeros(packed_cpu.shape[0], count, dtype=torch.uint8)

        for index in range(count):
            value = torch.zeros(packed_cpu.shape[0], dtype=torch.uint8)
            bit_base = index * self.angle_bits
            for bit in range(self.angle_bits):
                byte_index = (bit_base + bit) // 8
                shift = 7 - ((bit_base + bit) % 8)
                value = (value << 1) | ((packed_cpu[:, byte_index] >> shift) & 1)
            unpacked[:, index] = value

        return unpacked.to(packed.device)

    def packed_memory_ratio(self, embeddings: torch.Tensor, compressed: PolarCompressed) -> float:
        original_bytes = embeddings.element_size() * embeddings.nelement()
        packed_codes = self.pack_codes(compressed.angle_codes)
        compressed_bytes = (
            packed_codes.element_size() * packed_codes.nelement()
            + compressed.norms.element_size() * compressed.norms.nelement()
        )
        return original_bytes / compressed_bytes

    def save(self, path: str):
        torch.save(
            {
                "dim": self.dim,
                "padded_dim": self.padded_dim,
                "angle_bits": self.angle_bits,
                "device": self.device,
                "seed": self.seed,
                "codebook": self.codebook,
                "codebook_grid_size": self.codebook_grid_size,
                "S": self.S.cpu(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "PolarQuantCompressor":
        data = torch.load(path)
        obj = cls.__new__(cls)
        obj.dim = data["dim"]
        obj.padded_dim = data["padded_dim"]
        obj.angle_bits = data["angle_bits"]
        obj.n_bins = 2 ** obj.angle_bits
        obj.device = device
        obj.seed = data["seed"]
        obj.codebook = data["codebook"]
        obj.codebook_grid_size = data["codebook_grid_size"]
        obj.level_sizes = obj._compute_level_sizes(obj.padded_dim)
        obj.total_angles = sum(obj.level_sizes)
        obj.S = data["S"].to(device)
        obj.angle_boundaries, obj.angle_centers = obj._build_angle_codebooks()
        return obj
