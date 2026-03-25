"""
TurboQuant reference compressor - PyTorch (Phase 3)

This module composes a PolarQuant base quantizer with a 1-bit residual
correction path. The implementation is intentionally a reference path:

- it reuses the PolarQuant random rotation
- it stores a 1-bit residual sign per rotated dimension
- it stores one residual scale per vector

This keeps the total budget close to 3 bits/dim for the common 2-bit PolarQuant
base while remaining simple enough to validate before the MLX-native phase.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from polar_quant import PolarCodebook, PolarCompressed, PolarQuantCompressor


ResidualScaleMode = Literal["rms", "mean_abs"]


@dataclass(frozen=True)
class TurboCompressed:
    polar: PolarCompressed
    residual_signs: torch.Tensor
    residual_scale: torch.Tensor
    residual_scale_mode: ResidualScaleMode

    @property
    def n_residual_dims(self) -> int:
        return int(self.residual_signs.shape[1])


class TurboQuantCompressor:
    """
    TurboQuant-style reference compressor.

    Design choices for this Phase 3 reference:
      1. PolarQuant provides the low-bit base approximation.
      2. Residuals are computed in the same rotated space.
      3. Residual correction uses 1-bit signs plus one scalar scale per vector.

    This is a practical PyTorch validation path, not the final MLX-native kernel.
    """

    def __init__(
        self,
        dim: int,
        total_bits: int = 3,
        device: str = "cpu",
        seed: int = 42,
        polar_codebook: PolarCodebook = "analytic",
        residual_scale_mode: ResidualScaleMode = "rms",
    ):
        if total_bits < 2:
            raise ValueError(f"total_bits must be >= 2, got {total_bits}")

        self.dim = dim
        self.total_bits = total_bits
        self.device = device
        self.seed = seed
        self.polar_codebook = polar_codebook
        self.residual_scale_mode = residual_scale_mode

        self.polar = PolarQuantCompressor(
            dim=dim,
            angle_bits=total_bits - 1,
            device=device,
            seed=seed,
            codebook=polar_codebook,
        )
        self.padded_dim = self.polar.padded_dim

    @staticmethod
    def _to_signs(tensor: torch.Tensor) -> torch.Tensor:
        signs = torch.sign(tensor)
        signs[signs == 0] = 1.0
        return signs

    def _residual_scale(self, residual_rotated: torch.Tensor) -> torch.Tensor:
        if self.residual_scale_mode == "rms":
            return residual_rotated.pow(2).mean(dim=1).sqrt()
        if self.residual_scale_mode == "mean_abs":
            return residual_rotated.abs().mean(dim=1)
        raise ValueError(f"Unsupported residual_scale_mode: {self.residual_scale_mode}")

    def _decoded_residual(self, compressed: TurboCompressed) -> torch.Tensor:
        return compressed.residual_signs * compressed.residual_scale.to(self.device).unsqueeze(1)

    def rotate_query(self, query: torch.Tensor) -> torch.Tensor:
        return self.polar.rotate_query(query)

    def compress(self, embeddings: torch.Tensor) -> TurboCompressed:
        rotated = self.polar._rotate(embeddings)
        polar_compressed = self.polar.compress(embeddings)
        polar_reconstruction = self.polar.decode_rotated(polar_compressed)
        residual_rotated = rotated - polar_reconstruction

        return TurboCompressed(
            polar=polar_compressed,
            residual_signs=self._to_signs(residual_rotated),
            residual_scale=self._residual_scale(residual_rotated),
            residual_scale_mode=self.residual_scale_mode,
        )

    def decode_rotated(self, compressed: TurboCompressed) -> torch.Tensor:
        return self.polar.decode_rotated(compressed.polar) + self._decoded_residual(compressed)

    def decode(self, compressed: TurboCompressed) -> torch.Tensor:
        rotated = self.decode_rotated(compressed)[:, :self.dim]
        return rotated @ self.polar.S

    def score_rotated_query(self, rotated_query: torch.Tensor, compressed: TurboCompressed) -> torch.Tensor:
        polar_scores = self.polar.score_rotated_query(rotated_query, compressed.polar)
        residual_scores = self._decoded_residual(compressed) @ rotated_query
        return polar_scores + residual_scores

    def inner_product(self, query: torch.Tensor, compressed: TurboCompressed) -> torch.Tensor:
        return self.score_rotated_query(self.rotate_query(query), compressed)

    def theoretical_bits_per_dim(self, residual_scale_bits: int = 32) -> float:
        correction_bits = (self.padded_dim + residual_scale_bits) / self.dim
        return self.polar.theoretical_bits_per_dim() + correction_bits

    def pack_residual_signs(self, signs: torch.Tensor) -> torch.Tensor:
        binary = ((signs + 1) / 2).to(torch.uint8)
        n, d = binary.shape
        pad = (8 - d % 8) % 8
        if pad > 0:
            binary = torch.cat(
                [binary, torch.zeros(n, pad, dtype=torch.uint8, device=binary.device)],
                dim=1,
            )
        binary = binary.view(n, -1, 8)
        weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=binary.device)
        return (binary * weights).sum(dim=2).to(torch.uint8)

    def unpack_residual_signs(self, packed: torch.Tensor) -> torch.Tensor:
        weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=packed.device)
        unpacked = packed.unsqueeze(2).bitwise_and(weights).ne(0).float()
        return unpacked.view(packed.shape[0], -1)[:, :self.padded_dim] * 2 - 1

    def packed_memory_ratio(self, embeddings: torch.Tensor, compressed: TurboCompressed) -> float:
        original_bytes = embeddings.element_size() * embeddings.nelement()
        packed_angles = self.polar.pack_codes(compressed.polar.angle_codes)
        packed_residuals = self.pack_residual_signs(compressed.residual_signs)
        compressed_bytes = (
            packed_angles.element_size() * packed_angles.nelement()
            + packed_residuals.element_size() * packed_residuals.nelement()
            + compressed.polar.norms.element_size() * compressed.polar.norms.nelement()
            + compressed.residual_scale.element_size() * compressed.residual_scale.nelement()
        )
        return original_bytes / compressed_bytes

    def save(self, path: str):
        torch.save(
            {
                "dim": self.dim,
                "total_bits": self.total_bits,
                "device": self.device,
                "seed": self.seed,
                "polar_codebook": self.polar_codebook,
                "residual_scale_mode": self.residual_scale_mode,
                "polar_state": {
                    "dim": self.polar.dim,
                    "padded_dim": self.polar.padded_dim,
                    "angle_bits": self.polar.angle_bits,
                    "seed": self.polar.seed,
                    "codebook": self.polar.codebook,
                    "codebook_grid_size": self.polar.codebook_grid_size,
                    "S": self.polar.S.cpu(),
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "TurboQuantCompressor":
        data = torch.load(path)
        obj = cls(
            dim=data["dim"],
            total_bits=data["total_bits"],
            device=device,
            seed=data["seed"],
            polar_codebook=data["polar_codebook"],
            residual_scale_mode=data["residual_scale_mode"],
        )
        obj.polar.S = data["polar_state"]["S"].to(device)
        return obj
