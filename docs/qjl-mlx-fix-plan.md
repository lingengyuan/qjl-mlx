# qjl-mlx 修复计划 v2
> **重要更新（2026-03-26）**：截图显示社区最新发现推翻了部分原始分析。
> Fix-1 的方向已根据社区实证结果调整。
>
> **核心原则**：宁可失败得明确，也不要投机取巧地通过。
> 每个修复完成后必须对照论文原文逐条核验。

---

## 社区最新发现（修复前必读）

### 发现 1：QJL 残差阶段在推理场景中是不必要的

来源：TheTom（@no_stp_on_snek），turboquant_plus，2026-03-26 7:14 AM
> "the paper's QJL residual stage is unnecessary.
> multiple implementations confirmed this independently"

仓库：https://github.com/TheTom/turboquant_plus

TheTom 完整实现了 llama.cpp + TurboQuant，在 Apple Silicon 上跑通了
Qwen 3.5 35B-A3B MoE，3-bit 压缩，4.6x KV cache 压缩比，速度 102% of q8_0。
优化路径：739（fp32 rotation）→ 1074（fp16 WHT）→ 1411（half4 vectorized butterfly）
→ 2095（graph-side rotation）→ 2747（block-32 + graph WHT），全程未使用 QJL 残差。

**含义**：论文的 TURBOQUANTprod（带 QJL 残差）在理论上是无偏的，但在实际推理中
TURBOQUANTmse（纯 PolarQuant，不加 QJL 残差）效果已经足够，多个独立实现都证实了这一点。

原因分析：
- 注意力 softmax 对 logit 的绝对数值不敏感，只要 top-k 相对排序正确
- QJL 残差每次估计的方差是 O(1/d)，对 d=128（head dim）来说方差不小
- PolarQuant 的 MSE 已经足够小，残差纠错带来的期望收益小于引入的噪声

### 发现 2：pre-rotate queries 和 RoPE 不对易

来源：TheTom README
> "Pre-rotate-queries was abandoned after discovering WHT and RoPE don't commute."

含义：在 KV cache 场景中，keys 已经有 RoPE 旋转，再叠加 TurboQuant 的随机旋转会产生
矩阵不对易问题。DEJAN 的 Triton 方案（pre-rotate query）在理论上正确，但和 RoPE 冲突。

### 发现 3：PPL 验证比"coherent text"更可靠

来源：TheTom README
> "'coherent text' output means nothing. I shipped PPL 165 thinking it worked.
> always run perplexity."

含义：我们的 toy benchmark（15 文档 Recall@5）不够，需要 perplexity 级别的验证。

---

## 参考文献（修复时必须对照）

| 资源 | 链接 | 用于验证 |
|---|---|---|
| QJL 论文 | https://arxiv.org/abs/2406.03482 | Fix-1, Fix-3 |
| QJL 官方代码（JAX+CUDA）| https://github.com/amirzandieh/QJL | Fix-1 交叉验证 |
| PolarQuant 论文 | https://arxiv.org/abs/2502.02617 | Fix-2 |
| TurboQuant 论文全文 PDF | https://openreview.net/pdf/6593f484501e295cdbe7efcbc46d7f20fc7e741f.pdf | Fix-1, Fix-2, Fix-4 |
| TurboQuant arXiv | https://arxiv.org/abs/2504.19874 | Fix-1, Fix-4 |
| Google Research 博客 | https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/ | 全局核验 |
| TheTom turboquant_plus | https://github.com/TheTom/turboquant_plus | Fix-1 关键参考 |
| DEJAN Triton 分析 | https://dejan.ai/blog/turboquant/ | Fix-4 |
| tonbistudio PyTorch 实现 | https://github.com/tonbistudio/turboquant-pytorch | Fix-1 交叉验证 |

---

## 修复总览

| 编号 | 问题 | 修订状态 | 修复文件 | 顺序 |
|---|---|---|---|---|
| Fix-1 | TurboQuant 残差纠错：区分两种模式，诚实标注 | 🔴 方向已修订 | `turbo_quant.py` `turbo_quant_mlx.py` | **第一** |
| Fix-1b | theoretical_bits_per_dim 随 Fix-1 同步更新 | 🔴 连带 | `turbo_quant.py` `turbo_quant_mlx.py` | 随 Fix-1 |
| Fix-2 | PolarQuant codebook 改为 Lloyd-Max | 🟡 方向不变 | `polar_quant.py` | **第二** |
| Fix-3 | QJL hybrid "3-bit" 命名注释 | 🟡 方向不变 | `qjl_torch.py` | **第三** |
| Fix-4 | 评分路径注释 + RoPE 不对易警告 | 🟡 内容扩充 | `polar_quant.py` `turbo_quant.py` | **第三** |
| Fix-A | 增加中等规模验证（含 PPL 指引） | 🔵 内容扩充 | `tests/` 新增文件 | **第四** |
| Fix-C | MLX QR CPU fallback 版本注释 | 🔵 方向不变 | `turbo_quant_mlx.py` | 随 Fix-1 |

---

## Fix-1：诚实区分 TURBOQUANTmse 和 TURBOQUANTprod

### 背景（修订后的理解）

论文定义了两个变体：
- **TURBOQUANTmse**：纯 PolarQuant，MSE 最优，无 QJL 残差
- **TURBOQUANTprod**：PolarQuant + QJL 残差，内积无偏，理论最优

**社区实证结论**：在 LLM 推理（KV cache 场景）中，TURBOQUANTmse 效果足够好，
TURBOQUANTprod 的 QJL 残差在实践中不必要（TheTom、DEJAN 均独立验证）。

**原修复计划的错误**：原计划要求把当前启发式残差改为完整 QJL 残差（Algorithm 2），
但这对推理场景可能是错的方向。

**修订后的正确处理**：
1. 当前启发式实现（sign × rms_scale）是**错误的**——它既不是 TURBOQUANTmse（无残差），也不是 TURBOQUANTprod（完整 QJL），而是一个没有理论保证的中间态
2. 正确做法是：实现两个有名字的变体，在代码里诚实标注，让用户选择

### 当前错误代码

```python
# src/turbo_quant.py — 当前的启发式（既非 mse 也非 prod）
residual_signs = self._to_signs(residual_rotated)   # 直接取 sign，无独立旋转
residual_scale = rms(residual_rotated)              # per-vector 动态标量
# 解码：residual_signs * residual_scale             # 有偏，无理论保证
```

### 论文定义的两个变体

**TURBOQUANTmse（推理推荐）**

```
compress(x, b):
  idx = PolarQuant(x, b)     # 所有 bit 都给 PolarQuant
  return idx                 # 不存残差

score(q, idx):
  x̃ = dequant(idx)          # decode 近似向量
  return ⟨q, x̃⟩             # 直接内积（有偏，但实践中足够）
```

**TURBOQUANTprod（理论无偏）**

```
compress(x, b):
  idx = PolarQuant(x, b-1)   # b-1 bit 给 PolarQuant
  r = x - dequant(idx)       # 残差
  S = 独立随机正交矩阵（与 PolarQuant 的 Π 完全独立）
  qjl = sign(S @ r)          # 对残差做完整 QJL 变换
  γ = sqrt(π/2) / d          # 固定全局常数
  return (idx, qjl, γ)

score(q, idx, qjl, γ):
  polar_score = score_polar(q, idx)
  q_rot = S.T @ q            # query 旋转（不量化）
  qjl_score = qjl · q_rot    # 1-bit 点积
  return polar_score + γ * qjl_score  # 无偏估计
```

### 修改内容

**`src/turbo_quant.py` 修改：**

**改动 1：`TurboCompressed` dataclass 拆分**

```python
# 模式 1：纯 MSE（推理推荐）
@dataclass(frozen=True)
class TurboCompressedMSE:
    polar: PolarCompressed

# 模式 2：完整 prod（理论无偏）
@dataclass(frozen=True)
class TurboCompressedProd:
    polar: PolarCompressed
    qjl_signs: torch.Tensor   # sign(S_qjl @ residual)
    gamma: float              # sqrt(π/2) / padded_dim，固定常数，非 per-vector
```

**改动 2：`__init__` 支持两种模式**

```python
class TurboQuantCompressor:
    def __init__(
        self,
        dim: int,
        total_bits: int = 3,
        mode: Literal["mse", "prod"] = "mse",  # 新增 mode 参数
        device: str = "cpu",
        seed: int = 42,
        polar_codebook: PolarCodebook = "analytic",
    ):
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
        self.mode = mode
        self.polar = PolarQuantCompressor(
            dim=dim,
            angle_bits=total_bits if mode == "mse" else total_bits - 1,
            ...
        )
        self.padded_dim = self.polar.padded_dim

        if mode == "prod":
            # 独立 QJL 矩阵，seed+1 确保与 polar.S 统计独立
            torch.manual_seed(seed + 1)
            S_qjl = torch.randn(self.padded_dim, self.padded_dim)
            Q_qjl, _ = torch.linalg.qr(S_qjl)
            self.S_qjl = Q_qjl.to(device)
            self.gamma = float(np.sqrt(np.pi / 2)) / self.padded_dim
```

**改动 3：`compress()` 和 `score_rotated_query()` 按 mode 分支**

```python
def compress(self, embeddings):
    if self.mode == "mse":
        polar_compressed = self.polar.compress(embeddings)
        return TurboCompressedMSE(polar=polar_compressed)

    # mode == "prod"
    rotated = self.polar._rotate(embeddings)
    polar_compressed = self.polar.compress(embeddings)
    polar_reconstruction = self.polar.decode_rotated(polar_compressed)
    residual = rotated - polar_reconstruction

    # 完整 QJL：独立旋转 + sign（对应论文 Algorithm 2, Line 4-5）
    residual_qjl = residual @ self.S_qjl.T
    qjl_signs = torch.sign(residual_qjl)
    qjl_signs[qjl_signs == 0] = 1.0

    return TurboCompressedProd(
        polar=polar_compressed,
        qjl_signs=qjl_signs,
        gamma=self.gamma,
    )

def score_rotated_query(self, rotated_query, compressed):
    if isinstance(compressed, TurboCompressedMSE):
        return self.polar.score_rotated_query(rotated_query, compressed.polar)

    # TurboCompressedProd：polar + QJL 非对称估计
    polar_scores = self.polar.score_rotated_query(rotated_query, compressed.polar)
    q_qjl = rotated_query @ self.S_qjl.T
    qjl_scores = compressed.qjl_signs @ q_qjl
    return polar_scores + qjl_scores * compressed.gamma
```

**`src/turbo_quant_mlx.py` 同步修改**（两种 mode，S_qjl 用 MLX CPU 做 QR）。

### Fix-1b：同步更新 theoretical_bits_per_dim

```python
def theoretical_bits_per_dim(self) -> float:
    if self.mode == "mse":
        # 所有 bit 给 PolarQuant，无额外存储
        return self.polar.theoretical_bits_per_dim()
    else:
        # prod 模式：QJL sign bits，gamma 是全局常数不计入 per-vector
        correction_bits = self.padded_dim / self.dim
        return self.polar.theoretical_bits_per_dim() + correction_bits
```

### Fix-1 完成后的论文对照验证清单

```
□ 1. 打开 TurboQuant 论文 PDF（https://openreview.net/pdf/6593f484501e295cdbe7efcbc46d7f20fc7e741f.pdf）
      Algorithm 1（TURBOQUANTmse）与 mode="mse" 代码逐行对照：
        Line: idx = argmin_{c} ||Π·x - c||    → polar.compress(embeddings)
        Line: return idx                       → TurboCompressedMSE(polar=...)
      ✓ / ✗ ___

      Algorithm 2（TURBOQUANTprod）与 mode="prod" 代码逐行对照：
        Line: idx = QUANTmse(x, b-1)          → polar.compress(embeddings), b-1 bits
        Line: x̃ = DEQUANTmse(idx)             → polar.decode_rotated(...)
        Line: r = x - x̃                       → residual = rotated - polar_reconstruction
        Line: S ← 独立随机矩阵               → self.S_qjl（seed+1，与 polar.S 独立）
        Line: qjl = sign(S·r)                  → sign(residual @ S_qjl.T)
        Line: γ = sqrt(π/2)/d（固定常数）     → self.gamma = sqrt(π/2)/padded_dim
        Line: score = polar_score + γ·⟨S^T·q, qjl⟩ → polar_scores + gamma * (q_qjl @ qjl_signs)
      ✓ / ✗ ___

□ 2. 验证 mode="mse" 和 mode="prod" 各自的 bits/dim
      mse 模式：bits/dim = total_angles * angle_bits / dim + 32/dim（norm）
      prod 模式：bits/dim = (total_angles * (angle_bits) + padded_dim) / dim + 32/dim
      手动计算 dim=1024, total_bits=3，与代码输出比较
      ✓ / ✗ ___

□ 3. 验证 prod 模式的无偏性
      方法：500 对随机单位向量，计算 bias = |mean(score_prod - true_ip)|
      标准：bias < 0.05（参考 QJL Phase 1 的 test_unbiasedness）
      ✓ / ✗ ___

□ 4. 对照 TheTom README（https://github.com/TheTom/turboquant_plus）
      核对：他的 codebook.py 的 "optimal centroid computation (closed-form + Lloyd's)"
      是否和 Fix-2 的 Lloyd-Max 方向一致
      ✓ / ✗ ___

□ 5. 重跑 test_turbo.py
      mse 模式 Recall 应该 >= 原始实现（因为现在把所有 bit 都给了 PolarQuant）
      prod 模式 Recall 可能不同于原始实现（因为残差逻辑变了）
      如果 mse 模式 Recall 低于原始，说明 polar 初始化有 bug
      ✓ / ✗ ___

□ 6. 重跑 test_turbo_mlx.py
      mse 模式：PyTorch vs MLX max diff < 1e-4
      prod 模式：PyTorch vs MLX max diff < 1e-4
      ✓ / ✗ ___
```

---

## Fix-2：PolarQuant codebook 改为 Lloyd-Max 优化

### 背景

当前 analytic codebook 用等分位数（CDF 等概率分箱）。论文要求 Lloyd-Max 迭代。
TheTom README 也提到 "optimal centroid computation (closed-form + Lloyd's)"，
进一步确认了 Lloyd-Max 是正确方向。

### 当前错误代码

```python
# src/polar_quant.py — 当前：等分位数（非 MSE 最优）
quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
boundaries = np.interp(quantiles, cdf, grid)    # 等概率分箱
centers = np.interp(mid_quantiles, cdf, grid)   # CDF 中点
```

### 论文要求（PolarQuant arXiv:2502.02617, Section 3）

> "we design optimal Lloyd-Max quantizer for each coordinate by solving a
> continuous k-means problem"

Lloyd-Max 算法迭代满足两个条件直到收敛：
1. **质心条件**：每个 bin 的量化值 = 该区间内概率密度加权均值
2. **边界条件**：区间边界 = 相邻质心的中点

### 修改内容

**`src/polar_quant.py` 修改 `_build_analytic_level_codebook`：**

```python
def _build_analytic_level_codebook(
    self, level: int, lloyd_max_iters: int = 100
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build angle codebook using Lloyd-Max optimization over the analytic
    per-level angle density from PolarQuant (arXiv:2502.02617, Section 3).

    Angle distribution:
      Level 1:    uniform on [0, 2π)
      Level k>1:  proportional to sin(2θ)^(2^(k-1) - 1) on [0, π/2]

    Lloyd-Max finds MSE-optimal boundaries and centroids, strictly better
    than equal-quantile partitioning.
    """
    grid = np.linspace(0.0, math.pi / 2, self.codebook_grid_size)
    delta = grid[1] - grid[0]
    power = (2 ** (level - 1)) - 1
    pdf = np.sin(2 * grid) ** power
    pdf_norm = pdf / (np.trapz(pdf, grid) + 1e-30)

    # 初始化：等分位数作为 Lloyd-Max 起始点
    cdf = np.concatenate([[0.0],
        np.cumsum((pdf_norm[1:] + pdf_norm[:-1]) * 0.5 * delta)])
    cdf /= cdf[-1]
    boundaries = np.interp(np.linspace(0.0, 1.0, self.n_bins + 1), cdf, grid)

    # Lloyd-Max 迭代
    centers = np.zeros(self.n_bins, dtype=np.float64)
    for iteration in range(lloyd_max_iters):
        # Step 1：更新 centers（概率密度加权质心）
        for i in range(self.n_bins):
            mask = (grid >= boundaries[i]) & (grid <= boundaries[i + 1])
            denom = np.trapz(pdf_norm[mask], grid[mask])
            numer = np.trapz(grid[mask] * pdf_norm[mask], grid[mask])
            centers[i] = numer / denom if denom > 1e-30 else (boundaries[i] + boundaries[i+1]) / 2

        # Step 2：更新 boundaries（相邻质心中点）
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
```

`turbo_quant_mlx.py` 的 `_build_analytic_level_codebook` 同步修改（NumPy 逻辑相同，
返回 `np.ndarray` 后转为 `mx.array`）。

### Fix-2 完成后的论文对照验证清单

```
□ 1. 读 PolarQuant 论文 Section 3（arXiv:2502.02617）
      找到 "Lloyd-Max quantizer" 的定义，对照以下两个条件：
        条件1：centroid = E[θ | θ ∈ bin_i]（概率加权均值）
        条件2：boundary = (centroid_i + centroid_{i+1}) / 2（中点）
      确认代码的 Step 1 和 Step 2 对应这两个条件
      ✓ / ✗ ___

□ 2. 验证 Lloyd-Max 收敛
      打印每个 level 的最后迭代次数和最大 boundary change
      最大 change 应 < 1e-9；若 100 次还未收敛，检查边界退化情况
      ✓ / ✗ ___

□ 3. 验证重建质量提升（Lloyd-Max > 等分位数）
      运行 test_polar.py，对比：
        修复前：2-bit analytic cosine_mean = 0.889
        修复后：应 > 0.889
      如果下降，Lloyd-Max 实现有 bug，不能继续
      ✓ / ✗ ___

□ 4. 验证 Lloyd-Max 的 MSE 最优性
      方法：对同一批随机旋转向量：
        等分位数 codebook 重建 MSE vs Lloyd-Max 重建 MSE
      标准：Lloyd-Max MSE ≤ 等分位数 MSE（否则有 bug）
      ✓ / ✗ ___

□ 5. 对照 TheTom README 的描述
      链接：https://github.com/TheTom/turboquant_plus
      他的 codebook.py 注释 "optimal centroid computation (closed-form + Lloyd's)"
      与我们的迭代实现逻辑比较，确认方向一致
      ✓ / ✗ ___
```

---

## Fix-3：QJL hybrid compress_3bit 命名注释

### 修改内容

**`src/qjl_torch.py` 修改 `compress_3bit` docstring：**

```python
def compress_3bit(self, embeddings, n_outliers=8, outlier_mode="global"):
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
        Actual bits/dim ≈ 3.06
        Source: TurboQuant Algorithm 2

    Actual bits/dim is computed by hybrid_bits_per_dim().
    """
```

### Fix-3 完成后的验证清单

```
□ 1. 读 QJL 论文 Section 4.2（arXiv:2406.03482）
      确认 "outlier + 1-bit" 的混合方案与注释描述一致
      ✓ / ✗ ___

□ 2. 搜索 README.md 和所有文档中是否有混淆 "3-bit" 的地方，一并修正
      ✓ / ✗ ___

□ 3. 手动验证 bits/dim 计算（dim=1024, n_outliers=64）：
      (1024-64) × 1 + 64 × 32 = 3008 bits → 2.9375 bits/dim
      与 hybrid_bits_per_dim() 输出一致
      ✓ / ✗ ___
```

---

## Fix-4：评分路径注释 + RoPE 不对易警告

### 修改内容

**`src/polar_quant.py` `score_rotated_query` 注释扩充：**

```python
def score_rotated_query(self, rotated_query, compressed):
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
```

### Fix-4 完成后的验证清单

```
□ 1. 读 TurboQuant 论文 Section 4（arXiv:2504.19874）
      找到 KV cache 应用的描述，确认 rotation 在 RoPE 之前应用
      ✓ / ✗ ___

□ 2. 确认代码注释没有宣称"8x speedup"（当前实现无 fused kernel）
      ✓ / ✗ ___

□ 3. 确认 RoPE 不对易的警告只出现在 LLM KV cache 场景的注释里，
      不影响我们的向量检索（DocFlow）场景的用法
      ✓ / ✗ ___
```

---

## Fix-A：增加中等规模验证 + PPL 指引

### 背景

TheTom 的教训：coherent text ≠ 正确实现。需要 perplexity 作为量化指标。
对于我们的向量检索场景，等价指标是在 1000+ 文档上的 Recall。

### 修改内容

新建 `tests/test_at_scale.py`，使用随机单位向量（dim=1024，可复现）：

```python
"""
中等规模验证（1000 文档，50 查询）

使用随机单位向量确保可复现，不依赖外部数据集。
目的：验证算法在非 toy 场景下的行为，使 Recall 数字有参考意义。

评估指标：
  - Recall@1, Recall@5, Recall@10
  - 内积 Pearson 相关（衡量 score 排序保真度）
  - 内积 bias（衡量无偏性）
  - 内存压缩比（packed bytes / float32 bytes）

模式覆盖：
  - QJL 1-bit
  - PolarQuant 2-bit (analytic / uniform codebook)
  - TurboQuant mse（推荐）
  - TurboQuant prod（理论参考）
"""
```

### Fix-A 完成后的论文对照验证清单

```
□ 1. 对照 TurboQuant 论文 Table 1（LongBench Recall@5 结果）
      我们的方向应一致：TurboQuant mse ≥ PolarQuant 2-bit ≥ QJL 1-bit
      ✓ / ✗ ___

□ 2. 对照 TheTom 的实测数据
      他的 3-bit 在 Qwen 3.5 35B 上 PPL 偏差 1.3%
      我们的 mse 模式 Recall@5（1000 文档）应 > 90%
      如果低于 90%，找出 codebook 或旋转矩阵的实现问题
      ✓ / ✗ ___

□ 3. 验证 prod 模式的内积无偏性
      bias = |mean(prod_score - float32_score)|，应 < 0.05
      如果 mse 模式的 bias 比 prod 模式更小，说明 prod 实现有误
      ✓ / ✗ ___
```

---

## Fix-C：MLX QR CPU fallback 版本注释

**`src/turbo_quant_mlx.py` `_build_rotation_matrix` 加注释：**

```python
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
```

### Fix-C 验证

```
□ 运行 test_turbo_mlx.py 的正交性验证
  max abs error < 1e-4
  ✓ / ✗ ___
```

---

## 全局验证：所有 Fix 完成后的整体核对

### 代码 vs 论文逐行对照

```
□ 打开 TurboQuant 论文 PDF
  Algorithm 1（MSE 变体）逐行与 mode="mse" 对照：
    compress: PolarQuant(x, b)                       → polar.compress(), all b bits
    score:    ⟨q, DEQUANTmse(idx)⟩                  → decode → dot（reference path）
  ✓ / ✗ ___

  Algorithm 2（prod 变体）逐行与 mode="prod" 对照：
    compress step 1: PolarQuant(x, b-1)              → polar.compress(), b-1 bits
    compress step 2: r = x - x̃                      → residual = rotated - polar_recon
    compress step 3: S（独立矩阵）; qjl = sign(S·r)  → S_qjl（seed+1）; sign(r @ S_qjl.T)
    compress step 4: γ = sqrt(π/2)/d（固定常数）     → self.gamma
    score: polar_score + γ·⟨S^T·q, qjl⟩             → polar_scores + gamma * (q_qjl @ qjl)
  ✓ / ✗ ___

□ 打开 PolarQuant 论文 Section 3
  Lloyd-Max 两个条件在代码中的对应：
    质心条件：centroid = E[θ | θ ∈ bin_i]           → np.trapz(grid*pdf, grid) / np.trapz(pdf, grid)
    边界条件：boundary = midpoint(c_i, c_{i+1})     → (centers[:-1] + centers[1:]) / 2
  ✓ / ✗ ___

□ 打开 QJL 论文 Lemma 3.2
  确认 scaling = sqrt(π/2)/d 来源于无偏性引理
  ✓ / ✗ ___
```

### 数值测试套件（全部必须绿）

```bash
python tests/test_qjl.py          # unbiased=True, recall_1bit≥0.80, memory_ratio≥20x
python tests/test_polar.py        # 2-bit analytic cosine_mean > 0.889（Fix-2 验证）
python tests/test_turbo.py        # TurboQuant mse Recall ≥ PolarQuant 2-bit Recall
python tests/test_turbo_mlx.py    # max score diff < 1e-4, recall_match=True
python tests/test_at_scale.py     # Recall@5（1000 docs）> 0.90
```

### 社区交叉验证

```
□ 对照 tonbistudio/turboquant-pytorch
  他们的 TurboQuantProd 的 QJL 残差部分：
  □ 是否使用独立随机矩阵（不是直接 sign(residual)）
  □ 是否用固定 gamma（不是 per-vector 标量）
  ✓ / ✗ ___

□ 对照 TheTom/turboquant_plus
  他的 mode="mse" 实现是否和我们的 compress-all-to-polar 一致
  ✓ / ✗ ___
```

---

## 执行记录表

| Fix | 开始 | 完成 | 论文对照 | 数值验证 | 社区交叉 | 备注 |
|---|---|---|---|---|---|---|
| Fix-1 (mse) | | | ✓/✗ | ✓/✗ | ✓/✗ | |
| Fix-1 (prod) | | | ✓/✗ | ✓/✗ | ✓/✗ | |
| Fix-1b | | | ✓/✗ | ✓/✗ | — | |
| Fix-2 | | | ✓/✗ | ✓/✗ | ✓/✗ | |
| Fix-3 | | | ✓/✗ | ✓/✗ | — | |
| Fix-4 | | | ✓/✗ | — | ✓/✗ | |
| Fix-A | | | ✓/✗ | ✓/✗ | ✓/✗ | |
| Fix-C | | | — | ✓/✗ | — | |
| 全局验证 | | | ✓/✗ | ✓/✗ | ✓/✗ | |

---

*文档版本：v2.0*
*创建：2026-03-26*
*关键更新：根据 TheTom/@no_stp_on_snek 的社区实证，
  Fix-1 从"实现 QJL 残差"修订为"诚实区分 mse 和 prod 两种模式"。
  社区来源：https://github.com/TheTom/turboquant_plus*
