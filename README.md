# qjl-mlx

First MLX / Apple Silicon native implementation of QJL ([arXiv:2406.03482](https://arxiv.org/abs/2406.03482)) and TurboQuant ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874)).

## What is this?

**TurboQuant** is Google Research's ultra-low-precision KV cache quantization algorithm (PolarQuant + QJL). The official implementation is JAX + CUDA — this project brings it to Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

## Roadmap

| Phase | Description | Status |
|-------|-------------|--------|
| Phase 1 | QJL PyTorch reference + validation harness | ✅ Complete |
| Phase 2 | PolarQuant PyTorch reference + validation harness | ✅ Complete |
| Phase 3 | Full TurboQuant + MLX backend | ✅ Complete |
| Phase 4 | Vector store integration | Planned |

## Current status

The repository currently contains:

- a Phase 1 PyTorch QJL baseline at `src/qjl_torch.py`
- a Phase 2 PyTorch PolarQuant baseline at `src/polar_quant.py`
- a Phase 3 PyTorch TurboQuant reference at `src/turbo_quant.py`
- a Phase 3 MLX backend at `src/turbo_quant_mlx.py`
- validation scripts at `tests/test_qjl.py`, `tests/test_polar.py`, `tests/test_turbo.py`, and `tests/test_turbo_mlx.py`

On the local retrieval benchmark, the current references reach:

- `84%` `Recall@5` at `~2.03 bits/dim` with the paper-aligned analytic codebook
- `92%` `Recall@5` at `~3.03 bits/dim`
- `92%` `Recall@5` at `~3.06 bits/dim` for the best current TurboQuant reference config
- `88%` `Recall@5` for the paper-aligned TurboQuant reference config
- `0.000000` max score diff between the MLX backend and the PyTorch TurboQuant reference on the local parity check

The validated TurboQuant path now exists in both PyTorch and MLX forms. The next roadmap target is Phase 4 vector-store integration.

Within the current MLX backend, rotation initialization and angle binning now run in MLX; the remaining NumPy use is limited to fixed codebook table generation at initialization.

The GitHub repository is now published at `https://github.com/lingengyuan/qjl-mlx`.

## Quick Start

```bash
pip install -r requirements.txt
python tests/test_qjl.py
python tests/test_polar.py
python tests/test_turbo.py
python tests/test_turbo_mlx.py
```

## References

- QJL: [arXiv:2406.03482](https://arxiv.org/abs/2406.03482)
- PolarQuant: [arXiv:2502.02617](https://arxiv.org/abs/2502.02617)
- TurboQuant: [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
- MLX: [ml-explore.github.io/mlx](https://ml-explore.github.io/mlx)

## License

MIT
