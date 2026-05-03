# qjl-mlx

First MLX / Apple Silicon native implementation of QJL ([arXiv:2406.03482](https://arxiv.org/abs/2406.03482)) and TurboQuant ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874)).

## What is this?

**TurboQuant** is Google Research's ultra-low-precision KV cache quantization algorithm (PolarQuant + QJL). The official implementation is JAX + CUDA — this project brings it to Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

The implementation supports two paper-defined modes:

- **TURBOQUANTmse** (`mode="mse"`): all bits to PolarQuant. Biased but sufficient for LLM inference. Recommended for production. Confirmed by community implementations ([TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus)).
- **TURBOQUANTprod** (`mode="prod"`): PolarQuant (b-1 bits) + independent QJL residual (1 bit). Unbiased inner product estimator per Theorem 2. For research/theoretical validation.

## Roadmap

| Phase | Description | Status |
|-------|-------------|--------|
| Phase 1 | QJL PyTorch reference + validation harness | ✅ Complete |
| Phase 2 | PolarQuant PyTorch reference + validation harness | ✅ Complete |
| Phase 3 | Full TurboQuant (mse + prod) + MLX backend | ✅ Complete |
| Phase 4 | Downstream integration | ✅ Superseded by [gpt2-from-scratch](https://github.com/lingengyuan/gpt2-from-scratch) Phase 8/11 — TurboQuant integrated into GPT-2 attention, Δ PPL < 1.05, 9.14× KV cache memory compression on real LLM inference |

## Key metrics

| Method | bits/dim | Recall@5 (toy) | Recall@5 (1000 docs) | Pearson r |
|--------|----------|----------------|----------------------|-----------|
| QJL 1-bit | 1.0 | 88% | 33.6% | 0.796 |
| PolarQuant 2-bit | 2.03 | 88% | 46.4% | 0.890 |
| TURBOQUANTmse 3-bit | 3.03 | 92% | 71.6% | 0.971 |
| TURBOQUANTprod 3-bit | 3.03 | 88% | 48.8% | 0.903 |

- MLX backend vs PyTorch: `0.000000` max score diff (all 4 mode×codebook configs)
- TURBOQUANTprod unbiasedness: bias = 0.001 (< 0.05 threshold)
- PolarQuant codebooks use Lloyd-Max optimization (arXiv:2502.02617, Section 3)

## Quick Start

```bash
pip install -r requirements.txt
python tests/test_qjl.py
python tests/test_polar.py
python tests/test_turbo.py
python tests/test_turbo_mlx.py
python tests/test_at_scale.py
```

## References

- QJL: [arXiv:2406.03482](https://arxiv.org/abs/2406.03482)
- PolarQuant: [arXiv:2502.02617](https://arxiv.org/abs/2502.02617)
- TurboQuant: [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
- MLX: [ml-explore.github.io/mlx](https://ml-explore.github.io/mlx)

## License

MIT
