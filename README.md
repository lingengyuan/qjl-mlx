# qjl-mlx

First MLX / Apple Silicon native implementation of QJL ([arXiv:2406.03482](https://arxiv.org/abs/2406.03482)) and TurboQuant ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874)).

## What is this?

**TurboQuant** is Google Research's ultra-low-precision KV cache quantization algorithm (PolarQuant + QJL). The official implementation is JAX + CUDA — this project brings it to Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

## Roadmap

| Phase | Description | Status |
|-------|-------------|--------|
| Phase 1 | QJL PyTorch reference + validation harness | ✅ Complete |
| Phase 2 | PolarQuant PyTorch reference + validation harness | ✅ Complete |
| Phase 3 | Full TurboQuant + MLX native | Next |
| Phase 4 | Vector store integration | Planned |

## Current status

The repository currently contains:

- a Phase 1 PyTorch QJL baseline at `src/qjl_torch.py`
- a Phase 2 PyTorch PolarQuant baseline at `src/polar_quant.py`
- validation scripts at `tests/test_qjl.py` and `tests/test_polar.py`

On the local retrieval benchmark, the current PolarQuant reference reaches:

- `84%` `Recall@5` at `~2.03 bits/dim` with the paper-aligned analytic codebook
- `92%` `Recall@5` at `~3.03 bits/dim`

The main open work is now Phase 3: combining PolarQuant with QJL residual correction and then moving the reference path into MLX / Apple Silicon optimized kernels.

The GitHub repository is now published at `https://github.com/lingengyuan/qjl-mlx`.

## Quick Start

```bash
pip install -r requirements.txt
python tests/test_qjl.py
python tests/test_polar.py
```

## References

- QJL: [arXiv:2406.03482](https://arxiv.org/abs/2406.03482)
- PolarQuant: [arXiv:2502.02617](https://arxiv.org/abs/2502.02617)
- TurboQuant: [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
- MLX: [ml-explore.github.io/mlx](https://ml-explore.github.io/mlx)

## License

MIT
