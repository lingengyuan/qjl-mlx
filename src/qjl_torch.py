"""
QJL 向量压缩器 - PyTorch 版（Phase 1）

⚠️  说明：这是 QJL 独立实现，不是完整 TurboQuant。
    完整 TurboQuant = PolarQuant + QJL（Phase 3）

官方实现：JAX + CUDA（github.com/amirzandieh/QJL）
本版本：纯 PyTorch，兼容 M5 Mac MPS，不依赖 CUDA

算法来源：arXiv:2406.03482
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch


HybridOutlierMode = Literal["global", "per_vector"]


@dataclass(frozen=True)
class QJLHybridCompressed:
    """
    QJL 的混合精度表示。

    - `global`：所有向量共享同一组 outlier 维度，接近固定 bit budget。
    - `per_vector`：每个向量单独选择 outlier，用于诊断 recall 上限，
      但需要额外保存索引，因此不再是严格的 3-bit 预算。
    """

    signs: torch.Tensor
    outlier_idx: torch.Tensor
    outlier_vals: torch.Tensor
    outlier_mode: HybridOutlierMode

    @property
    def n_outliers(self) -> int:
        return int(self.outlier_idx.shape[-1])


class QJLCompressor:
    """
    QJL 向量压缩器

    核心思想：
        1. 用随机正交矩阵 S 旋转向量（JL 变换）
        2. 只保留旋转后每个维度的符号位（+1 或 -1）
        3. 检索时 query 保持高精度，key 用 1-bit，非对称估计内积

    数学保证（论文 Theorem 1）：
        E[<q, Q^{-1}(Q(k))>] = <q, k>（无偏估计）
    """

    def __init__(self, dim: int, device: str = "cpu", seed: int = 42):
        self.dim = dim
        self.device = device
        self.seed = seed

        # 正交化 JL 矩阵（QR 分解，论文 Section 3.1）
        torch.manual_seed(seed)
        S = torch.randn(dim, dim)
        Q, _ = torch.linalg.qr(S)
        self.S = Q.to(device)

    def _rotate(self, embeddings: torch.Tensor) -> torch.Tensor:
        return embeddings.to(self.device) @ self.S.T

    @staticmethod
    def _to_signs(rotated: torch.Tensor) -> torch.Tensor:
        signs = torch.sign(rotated)
        signs[signs == 0] = 1.0
        return signs

    def compress(self, embeddings: torch.Tensor) -> torch.Tensor:
        """1-bit 压缩：(N, dim) float32 → (N, dim) sign bits"""
        return self._to_signs(self._rotate(embeddings))

    def compress_3bit(
        self,
        embeddings: torch.Tensor,
        n_outliers: int = 8,
        outlier_mode: HybridOutlierMode = "global",
    ) -> QJLHybridCompressed:
        """
        QJL hybrid precision compression (QJL paper, arXiv:2406.03482, Section 4.2).

        ⚠️  NAMING: "3-bit" here ≠ TurboQuant's "3-bit". They are different algorithms:

          This method (QJL hybrid):
            (dim - n_outliers) dimensions → 1-bit sign
            n_outliers dimensions         → float32 (32 bits each)
            Actual bits/dim ≈ 2.94 (n_outliers=64, dim=1024)
            Source: QJL paper, Section 4.2

          TurboQuant mode="mse" (src/turbo_quant.py):
            All dimensions → PolarQuant (b bits)
            Actual bits/dim ≈ 3.03 at 3-bit setting
            Source: TurboQuant Algorithm 1

          TurboQuant mode="prod" (src/turbo_quant.py):
            PolarQuant (b-1 bits) + QJL residual sign (1 bit)
            Actual bits/dim ≈ 3.03
            Source: TurboQuant Algorithm 2

        Actual bits/dim is computed by hybrid_bits_per_dim().
        """
        if not 0 < n_outliers < self.dim:
            raise ValueError(f"n_outliers must be in (0, {self.dim}), got {n_outliers}")

        rotated = self._rotate(embeddings)
        signs = self._to_signs(rotated)

        if outlier_mode == "global":
            energy = rotated.abs().mean(dim=0)
            outlier_idx = energy.topk(n_outliers).indices
            outlier_vals = rotated[:, outlier_idx]

            mask = torch.ones(self.dim, dtype=torch.bool, device=self.device)
            mask[outlier_idx] = False
            return QJLHybridCompressed(
                signs=signs[:, mask],
                outlier_idx=outlier_idx,
                outlier_vals=outlier_vals,
                outlier_mode=outlier_mode,
            )

        if outlier_mode == "per_vector":
            outlier_idx = rotated.abs().topk(n_outliers, dim=1).indices
            outlier_vals = torch.gather(rotated, 1, outlier_idx)
            masked_signs = signs.clone()
            masked_signs.scatter_(1, outlier_idx, 0.0)
            return QJLHybridCompressed(
                signs=masked_signs,
                outlier_idx=outlier_idx,
                outlier_vals=outlier_vals,
                outlier_mode=outlier_mode,
            )

        raise ValueError(f"Unsupported outlier_mode: {outlier_mode}")

    def rotate_query(self, query: torch.Tensor) -> torch.Tensor:
        return query.to(self.device) @ self.S.T

    def inner_product(
        self,
        query: torch.Tensor,
        compressed: torch.Tensor
    ) -> torch.Tensor:
        """
        非对称内积估计

        query: float32（高精度，不压缩）
        compressed: 1-bit sign bits
        """
        q_rotated = self.rotate_query(query)
        scores = compressed @ q_rotated
        scaling = float(np.sqrt(np.pi / 2)) / self.dim
        return scores * scaling

    def inner_product_3bit(
        self,
        query: torch.Tensor,
        compressed: QJLHybridCompressed | torch.Tensor,
        outlier_idx: torch.Tensor | None = None,
        outlier_vals: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """3-bit 混合精度内积（在旋转空间计算）"""
        if isinstance(compressed, QJLHybridCompressed):
            hybrid = compressed
        else:
            if outlier_idx is None or outlier_vals is None:
                raise TypeError("outlier_idx and outlier_vals are required for legacy 3-bit calls")
            hybrid = QJLHybridCompressed(
                signs=compressed,
                outlier_idx=outlier_idx,
                outlier_vals=outlier_vals,
                outlier_mode="global",
            )

        q_rotated = self.rotate_query(query)
        if hybrid.outlier_mode == "global":
            mask = torch.ones(self.dim, dtype=torch.bool, device=self.device)
            mask[hybrid.outlier_idx] = False
            outlier_scores = hybrid.outlier_vals @ q_rotated[hybrid.outlier_idx]
            normal_scores = hybrid.signs @ q_rotated[mask]
            scaling = float(np.sqrt(np.pi / 2)) / self.dim
            return outlier_scores + normal_scores * scaling

        if hybrid.outlier_mode == "per_vector":
            q_expanded = q_rotated.unsqueeze(0).expand(hybrid.outlier_idx.shape[0], -1)
            outlier_query = torch.gather(q_expanded, 1, hybrid.outlier_idx)
            outlier_scores = (hybrid.outlier_vals * outlier_query).sum(dim=1)
            normal_scores = hybrid.signs @ q_rotated
            scaling = float(np.sqrt(np.pi / 2)) / self.dim
            return outlier_scores + normal_scores * scaling

        raise ValueError(f"Unsupported outlier_mode: {hybrid.outlier_mode}")

    def hybrid_bits_per_dim(self, compressed: QJLHybridCompressed) -> float:
        """
        估算每个向量的存储成本。

        `global` 模式忽略了“共享 outlier 索引表”的一次性开销，因为它按语料共享。
        `per_vector` 模式会把每个向量的索引存储开销计入结果。
        """
        float_bits = compressed.outlier_vals.element_size() * 8

        if compressed.outlier_mode == "global":
            sign_bits = self.dim - compressed.n_outliers
            total_bits = sign_bits + compressed.n_outliers * float_bits
            return total_bits / self.dim

        if compressed.outlier_mode == "per_vector":
            index_bits = max(1, math.ceil(math.log2(self.dim)))
            total_bits = self.dim + compressed.n_outliers * (float_bits + index_bits)
            return total_bits / self.dim

        raise ValueError(f"Unsupported outlier_mode: {compressed.outlier_mode}")

    def pack_bits(self, signs: torch.Tensor) -> torch.Tensor:
        """打包为真正的 1-bit 存储（节省 32x 内存）"""
        binary = ((signs + 1) / 2).to(torch.uint8)  # -1→0, +1→1
        n, d = binary.shape
        # 补齐到 8 的倍数
        pad = (8 - d % 8) % 8
        if pad > 0:
            binary = torch.cat([binary, torch.zeros(n, pad, dtype=torch.uint8, device=binary.device)], dim=1)
        binary = binary.view(n, -1, 8)
        weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=binary.device)
        return (binary * weights).sum(dim=2).to(torch.uint8)

    def unpack_bits(self, packed: torch.Tensor) -> torch.Tensor:
        weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=packed.device)
        unpacked = packed.unsqueeze(2).bitwise_and(weights).ne(0).float()
        return unpacked.view(packed.shape[0], -1)[:, :self.dim] * 2 - 1

    def save(self, path: str):
        torch.save({"dim": self.dim, "seed": self.seed, "S": self.S.cpu()}, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "QJLCompressor":
        data = torch.load(path)
        obj = cls.__new__(cls)
        obj.dim = data["dim"]
        obj.seed = data["seed"]
        obj.device = device
        obj.S = data["S"].to(device)
        return obj
