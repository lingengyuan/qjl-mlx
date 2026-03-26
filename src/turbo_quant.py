"""
TurboQuant reference compressor - PyTorch (Phase 3)

Two modes matching the paper's two variants (arXiv:2504.19874):

  mode="mse"  → TURBOQUANTmse (Algorithm 1): all bits to PolarQuant.
                Biased inner product estimator, but sufficient for LLM inference.
                Recommended for production. Confirmed by multiple community
                implementations (TheTom/turboquant_plus, DEJAN/Triton).

  mode="prod" → TURBOQUANTprod (Algorithm 2): PolarQuant (b-1 bits) + QJL
                residual (1 bit) with an independent random rotation.
                Unbiased inner product estimator (Theorem 2). Community evidence
                suggests the QJL stage adds noise without helping recall in
                practice. Use for research / theoretical validation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Union

import numpy as np
import torch

from polar_quant import PolarCodebook, PolarCompressed, PolarQuantCompressor


TurboMode = Literal["mse", "prod"]


@dataclass(frozen=True)
class TurboCompressedMSE:
    """TURBOQUANTmse: pure PolarQuant, no residual (Algorithm 1)."""
    polar: PolarCompressed


@dataclass(frozen=True)
class TurboCompressedProd:
    """TURBOQUANTprod: PolarQuant + independent QJL residual (Algorithm 2)."""
    polar: PolarCompressed
    qjl_signs: torch.Tensor   # sign(S_qjl @ residual), shape (N, padded_dim)
    gamma: float               # sqrt(π/2) / padded_dim, fixed global constant


TurboCompressed = Union[TurboCompressedMSE, TurboCompressedProd]


class TurboQuantCompressor:
    """
    TurboQuant compressor with two modes matching the paper's two variants.

    mode="mse"  → TURBOQUANTmse: PolarQuant only, all bits to polar stage.
                  Biased inner product estimator, but sufficient for LLM inference.
                  Recommended for production. Confirmed by multiple community
                  implementations (TheTom/turboquant_plus, DEJAN/Triton).
                  See: https://arxiv.org/abs/2504.19874, Algorithm 1.

    mode="prod" → TURBOQUANTprod: PolarQuant (b-1 bits) + QJL residual (1 bit).
                  Unbiased inner product estimator with near-optimal distortion.
                  Theoretically optimal per Theorem 2, but community evidence
                  suggests the QJL stage adds noise without improving recall in
                  practice. Use for research / theoretical validation only.
                  See: https://arxiv.org/abs/2504.19874, Algorithm 2.
    """

    def __init__(
        self,
        dim: int,
        total_bits: int = 3,
        mode: TurboMode = "mse",
        device: str = "cpu",
        seed: int = 42,
        polar_codebook: PolarCodebook = "analytic",
    ):
        if total_bits < 2:
            raise ValueError(f"total_bits must be >= 2, got {total_bits}")

        self.dim = dim
        self.total_bits = total_bits
        self.mode = mode
        self.device = device
        self.seed = seed
        self.polar_codebook = polar_codebook

        polar_angle_bits = total_bits if mode == "mse" else total_bits - 1
        self.polar = PolarQuantCompressor(
            dim=dim,
            angle_bits=polar_angle_bits,
            device=device,
            seed=seed,
            codebook=polar_codebook,
        )
        self.padded_dim = self.polar.padded_dim

        if mode == "prod":
            # Independent QJL rotation matrix (seed+1 ensures statistical
            # independence from polar.S, per Algorithm 2 Line 4).
            torch.manual_seed(seed + 1)
            S_qjl_raw = torch.randn(self.padded_dim, self.padded_dim)
            Q_qjl, _ = torch.linalg.qr(S_qjl_raw)
            self.S_qjl = Q_qjl.to(device)
            # Fixed global constant (Lemma 3.2, arXiv:2406.03482).
            self.gamma = float(np.sqrt(np.pi / 2)) / self.padded_dim

    @staticmethod
    def _to_signs(tensor: torch.Tensor) -> torch.Tensor:
        signs = torch.sign(tensor)
        signs[signs == 0] = 1.0
        return signs

    def rotate_query(self, query: torch.Tensor) -> torch.Tensor:
        return self.polar.rotate_query(query)

    def compress(self, embeddings: torch.Tensor) -> TurboCompressed:
        if self.mode == "mse":
            polar_compressed = self.polar.compress(embeddings)
            return TurboCompressedMSE(polar=polar_compressed)

        # mode == "prod": PolarQuant (b-1 bits) + QJL residual (1 bit)
        rotated = self.polar._rotate(embeddings)
        polar_compressed = self.polar.compress(embeddings)
        polar_reconstruction = self.polar.decode_rotated(polar_compressed)
        residual = rotated - polar_reconstruction

        # Complete QJL: independent rotation + sign (Algorithm 2, Lines 4-5)
        residual_qjl = residual @ self.S_qjl.T
        qjl_signs = self._to_signs(residual_qjl)

        return TurboCompressedProd(
            polar=polar_compressed,
            qjl_signs=qjl_signs,
            gamma=self.gamma,
        )

    def decode_rotated(self, compressed: TurboCompressed) -> torch.Tensor:
        if isinstance(compressed, TurboCompressedMSE):
            return self.polar.decode_rotated(compressed.polar)
        # prod: polar reconstruction + QJL decode (gamma * S_qjl^T @ signs)
        polar_recon = self.polar.decode_rotated(compressed.polar)
        qjl_recon = compressed.gamma * (compressed.qjl_signs @ self.S_qjl)
        return polar_recon + qjl_recon

    def decode(self, compressed: TurboCompressed) -> torch.Tensor:
        rotated = self.decode_rotated(compressed)[:, :self.dim]
        return rotated @ self.polar.S

    def score_rotated_query(self, rotated_query: torch.Tensor, compressed: TurboCompressed) -> torch.Tensor:
        if isinstance(compressed, TurboCompressedMSE):
            return self.polar.score_rotated_query(rotated_query, compressed.polar)

        # TurboCompressedProd: polar + QJL asymmetric estimator
        polar_scores = self.polar.score_rotated_query(rotated_query, compressed.polar)
        q_qjl = rotated_query @ self.S_qjl.T
        qjl_scores = compressed.qjl_signs @ q_qjl
        return polar_scores + qjl_scores * compressed.gamma

    def inner_product(self, query: torch.Tensor, compressed: TurboCompressed) -> torch.Tensor:
        return self.score_rotated_query(self.rotate_query(query), compressed)

    def theoretical_bits_per_dim(self) -> float:
        if self.mode == "mse":
            return self.polar.theoretical_bits_per_dim()
        # prod: polar bits + 1 QJL sign bit per padded dimension
        # gamma is a fixed global constant, not stored per vector
        correction_bits = self.padded_dim / self.dim
        return self.polar.theoretical_bits_per_dim() + correction_bits

    def pack_qjl_signs(self, signs: torch.Tensor) -> torch.Tensor:
        """Pack QJL sign bits (prod mode only)."""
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

    def unpack_qjl_signs(self, packed: torch.Tensor) -> torch.Tensor:
        """Unpack QJL sign bits (prod mode only)."""
        weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=packed.device)
        unpacked = packed.unsqueeze(2).bitwise_and(weights).ne(0).float()
        return unpacked.view(packed.shape[0], -1)[:, :self.padded_dim] * 2 - 1

    def packed_memory_ratio(self, embeddings: torch.Tensor, compressed: TurboCompressed) -> float:
        original_bytes = embeddings.element_size() * embeddings.nelement()
        packed_angles = self.polar.pack_codes(compressed.polar.angle_codes)
        compressed_bytes = (
            packed_angles.element_size() * packed_angles.nelement()
            + compressed.polar.norms.element_size() * compressed.polar.norms.nelement()
        )
        if isinstance(compressed, TurboCompressedProd):
            packed_qjl = self.pack_qjl_signs(compressed.qjl_signs)
            compressed_bytes += packed_qjl.element_size() * packed_qjl.nelement()
        return original_bytes / compressed_bytes

    def save(self, path: str):
        state = {
            "dim": self.dim,
            "total_bits": self.total_bits,
            "mode": self.mode,
            "device": self.device,
            "seed": self.seed,
            "polar_codebook": self.polar_codebook,
            "polar_state": {
                "dim": self.polar.dim,
                "padded_dim": self.polar.padded_dim,
                "angle_bits": self.polar.angle_bits,
                "seed": self.polar.seed,
                "codebook": self.polar.codebook,
                "codebook_grid_size": self.polar.codebook_grid_size,
                "S": self.polar.S.cpu(),
            },
        }
        if self.mode == "prod":
            state["S_qjl"] = self.S_qjl.cpu()
        torch.save(state, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "TurboQuantCompressor":
        data = torch.load(path)
        obj = cls(
            dim=data["dim"],
            total_bits=data["total_bits"],
            mode=data.get("mode", "mse"),
            device=device,
            seed=data["seed"],
            polar_codebook=data["polar_codebook"],
        )
        obj.polar.S = data["polar_state"]["S"].to(device)
        if obj.mode == "prod" and "S_qjl" in data:
            obj.S_qjl = data["S_qjl"].to(device)
        return obj
