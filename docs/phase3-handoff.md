# Phase 3 Handoff - TurboQuant Reference + MLX Backend

## Phase goal

Implement TurboQuant in both PyTorch and MLX with two paper-defined modes:

- **TURBOQUANTmse** (Algorithm 1): all bits to PolarQuant, no QJL residual
- **TURBOQUANTprod** (Algorithm 2): PolarQuant (b-1 bits) + independent QJL residual (1 bit)

Plus Lloyd-Max optimized codebooks and medium-scale validation.

## Completion status

- Phase 3 is **fully complete** (fixes v2 applied).

## Completed work

- `src/turbo_quant.py`: Two modes (mse/prod), independent QJL rotation for prod
- `src/turbo_quant_mlx.py`: MLX backend with both modes, QR CPU fallback
- `src/polar_quant.py`: Lloyd-Max codebook optimization (arXiv:2502.02617)
- `src/qjl_torch.py`: Clarified naming (QJL hybrid 3-bit ≠ TurboQuant 3-bit)
- `tests/test_turbo.py`: Tests both modes, prod unbiasedness check
- `tests/test_turbo_mlx.py`: Parity for all 4 mode×codebook configs
- `tests/test_at_scale.py`: 1000-doc medium-scale validation
- Updated `README.md` with two-mode description and at-scale metrics
- Added `src/turbo_quant_mlx.py`
- Added `tests/test_turbo_mlx.py`
- Added `tests/test_at_scale.py`
- Generated `results/phase3_turbo_mlx.json`
- Generated `results/at_scale_validation.json`
- Added `mlx` to `requirements.txt`

## Main files and artifacts

- `src/turbo_quant.py` (mse + prod modes)
- `src/turbo_quant_mlx.py` (MLX backend, mse + prod)
- `src/polar_quant.py` (Lloyd-Max codebooks)
- `src/qjl_torch.py` (clarified naming)
- `tests/test_turbo.py`
- `tests/test_turbo_mlx.py`
- `tests/test_at_scale.py`
- `results/phase3_turbo.json`
- `results/phase3_turbo_mlx.json`
- `results/at_scale_validation.json`
- `docs/phase3-handoff.md`

## Validation run

Command:

```bash
python tests/test_turbo.py
python tests/test_turbo_mlx.py
python tests/test_at_scale.py
```

Key results (toy benchmark, 15 docs):

- QJL 1-bit `Recall@5`: `88%`
- PolarQuant 2-bit analytic `Recall@5`: `88%` (Lloyd-Max improved from 84%)
- TURBOQUANTmse best (uniform) `Recall@5`: `92%` at `3.03 bits/dim`
- TURBOQUANTprod best (uniform) `Recall@5`: `88%` at `3.03 bits/dim`
- TURBOQUANTprod unbiasedness: bias = `0.001` < 0.05 ✅
- MLX vs PyTorch score max abs diff: `0.000000` (all 4 configs)

Key results (at-scale, 1000 docs):

- TURBOQUANTmse 3-bit `Recall@5`: `71.6%`, Pearson r = `0.971`
- TURBOQUANTprod 3-bit `Recall@5`: `48.8%`, Pearson r = `0.903`
- prod bias: `0.000010` (unbiased ✅)
- mse = PolarQuant 3-bit (confirmed: mse with total_bits=3 gives all bits to polar)

## Problems encountered and solutions

### 1. Original heuristic residual (sign × rms_scale) had no theoretical guarantee

Problem:

- The original Phase 3 implementation used `sign(residual) * per_vector_rms_scale` — neither TURBOQUANTmse (no residual) nor TURBOQUANTprod (independent QJL rotation). It was an ad-hoc middle ground with no paper backing.

Solution:

- Refactored into two explicit modes matching the paper (arXiv:2504.19874):
  - `mse`: all bits to PolarQuant, no residual (Algorithm 1)
  - `prod`: independent QJL rotation + fixed gamma (Algorithm 2)
- Community evidence (TheTom/turboquant_plus, DEJAN) confirms mse is sufficient for inference.

### 2. TURBOQUANTprod recall is lower than mse in practice

Problem:

- At 1000 docs, prod (48.8%) is significantly worse than mse (71.6%), despite being theoretically unbiased.

Root cause:

- QJL residual estimation has variance O(1/d). For d=1024, the noise overwhelms the correction benefit.
- Attention softmax only needs relative ordering, not absolute accuracy.

Status: **Accepted limitation**, documented honestly. mse is the recommended mode.

### 3. Equal-quantile codebooks were not MSE-optimal

Problem:

- Original analytic codebook used CDF equal-quantile partitioning, not the Lloyd-Max quantizer specified in PolarQuant (arXiv:2502.02617, Section 3).

Solution:

- Implemented Lloyd-Max iteration (centroid = pdf-weighted mean, boundary = midpoint of adjacent centroids) with convergence check.

Outcome:

- 2-bit analytic cosine improved 0.889 → 0.891
- 2-bit analytic Recall@5 improved 84% → 88% on toy benchmark

### 4. np.trapz removed in NumPy 2.x

Problem: `np.trapz` no longer exists in NumPy 2.4.3.

Solution: Replaced with `np.trapezoid`.

### 5. MLX QR only works on CPU (unchanged from earlier)

Same as before: `mx.linalg.qr` forced to CPU, wrapped in try/finally.

### 6. MLX lacks searchsorted/bucketize (unchanged from earlier)

Same as before: broadcast comparison replacement.

## Remaining limitations

- Fixed codebook tables generated from NumPy at initialization
- Reference scoring is decode-then-dot (slow, no fused kernel)
- RoPE incompatibility for KV cache use (rotation and RoPE don't commute)
- Phase 4 vector-store integration has not started

## Recommended next step

1. Commit and push the fix-v2 changes
2. Start Phase 4 vector-store integration
3. Consider uniform codebook as default for retrieval use cases
