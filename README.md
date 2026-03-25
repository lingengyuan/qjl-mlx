# qjl-mlx

First MLX / Apple Silicon native implementation of QJL ([arXiv:2406.03482](https://arxiv.org/abs/2406.03482)) and TurboQuant ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874)).

## What is this?

**TurboQuant** is Google Research's ultra-low-precision KV cache quantization algorithm (PolarQuant + QJL). The official implementation is JAX + CUDA — this project brings it to Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

## Roadmap

| Phase | Description | Status |
|-------|-------------|--------|
| Phase 1 | QJL PyTorch reference + validation harness | ✅ Complete |
| Phase 2 | PolarQuant implementation | Next |
| Phase 3 | Full TurboQuant + MLX native | Planned |
| Phase 4 | Vector store integration | Planned |

## Current status

The repository currently contains the Phase 1 PyTorch QJL baseline plus a validation script at `tests/test_qjl.py`.

The main open issue is the hybrid QJL "3-bit" path: under a near-`3 bits/dim` global outlier budget, recall still trails the 1-bit baseline. That makes `PolarQuant` the next meaningful algorithmic step, while MLX / bit-packed kernels remain the path to runtime speedups.

The GitHub repository is now published at `https://github.com/lingengyuan/qjl-mlx`.

## Quick Start

```bash
pip install -r requirements.txt
python tests/test_qjl.py
```

## References

- QJL: [arXiv:2406.03482](https://arxiv.org/abs/2406.03482)
- PolarQuant: [arXiv:2502.02617](https://arxiv.org/abs/2502.02617)
- TurboQuant: [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
- MLX: [ml-explore.github.io/mlx](https://ml-explore.github.io/mlx)

## License

MIT
