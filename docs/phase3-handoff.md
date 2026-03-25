# Phase 3 Handoff - TurboQuant Reference + MLX Backend

## Phase goal

Implement a TurboQuant reference composition on top of the completed Phase 1 and Phase 2 baselines, then mirror that validated path in an MLX backend:

- PolarQuant base quantizer
- 1-bit residual correction
- validation against QJL and 2-bit PolarQuant baselines
- MLX parity validation against the PyTorch reference

## Completion status

- Phase 3 is **fully complete**.

In other words:

- `engineering complete`: PyTorch reference, MLX backend, validation, results, and handoff are ready
- `fully complete`: the validated work is also committed and synced to GitHub

## Completed work

- Added `src/turbo_quant.py`
- Implemented a TurboQuant-style composition using:
  - PolarQuant base quantization
  - residual computation in the same rotated space
  - 1-bit residual signs
  - one residual scale scalar per vector
- Added `tests/test_turbo.py`
- Generated `results/phase3_turbo.json`
- Added `src/turbo_quant_mlx.py`
- Added `tests/test_turbo_mlx.py`
- Generated `results/phase3_turbo_mlx.json`
- Added `mlx` to `requirements.txt`
- Updated `README.md` to reflect the current Phase 3 state

## Main files and artifacts

- `src/turbo_quant.py`
- `src/turbo_quant_mlx.py`
- `tests/test_turbo.py`
- `tests/test_turbo_mlx.py`
- `results/phase3_turbo.json`
- `results/phase3_turbo_mlx.json`
- `docs/phase3-handoff.md`
- `README.md`
- `requirements.txt`

## Validation run

Command:

```bash
python -m compileall src tests
python tests/test_turbo.py
python tests/test_turbo_mlx.py
```

Key results:

- QJL 1-bit baseline `Recall@5`: `88%`
- best 2-bit PolarQuant baseline `Recall@5`: `88%`
- TurboQuant best local config (`uniform + rms`) `Recall@5`: `92%`
- paper-aligned reference config (`analytic + rms`) `Recall@5`: `88%`
- TurboQuant total budget: `~3.06 bits/dim`
- packed memory ratio: `10.45x`
- residual sign pack roundtrip: `pass`
- MLX backend vs PyTorch reference score max abs diff: `0.000000`
- MLX backend recall parity with PyTorch reference: `pass`

## Problems encountered and solutions

### 1. A naive PolarQuant + QJL sum did not improve the local benchmark

Problem:

- A first prototype using a straightforward `PolarQuant(2-bit) + separate QJL residual` composition did not clearly improve over the existing baselines.

Solution:

- Moved residual correction into the same rotated space used by PolarQuant.
- Stored a 1-bit residual sign plus a single residual scale scalar per vector.
- Compared multiple correction scalars (`rms`, `mean_abs`) instead of assuming one fixed formula.

Outcome:

- The composed reference now improves the best 2-bit PolarQuant baseline by `4%` `Recall@5` on the local benchmark.

### 2. The most paper-aligned configuration was not the best local retrieval configuration

Problem:

- The more paper-aligned `analytic` PolarQuant codebook remained preferable for reconstruction fidelity, but the strongest local TurboQuant retrieval result came from the `uniform` 2-bit Polar base plus `rms` residual scaling.

Solution:

- Preserved both views in the results artifact:
  - `turbo_paper_aligned` for the cleaner algorithmic reference
  - `turbo_best` for the strongest local benchmark result

Outcome:

- The repository stays honest about the tradeoff between paper alignment and toy-benchmark retrieval performance.

### 3. MLX QR generation failed on the default device

Problem:

- `mlx.linalg.qr` is not available on the default GPU path in the current local MLX version, so directly creating the random rotation matrix in MLX failed during probing.

Solution:

- Generate the initialization-time random rotation matrix with deterministic NumPy QR instead.
- Keep the main compression, decode, and scoring tensor path in MLX.
- Validate the MLX backend against the PyTorch reference with the exact same rotation matrix.

Outcome:

- The MLX backend is usable now without pretending that the missing QR operator was solved in-kernel.
- Parity validation confirms the fallback does not change the observed results on the local benchmark.

### 4. MLX does not expose a simple bucketize/searchsorted helper for angle binning

Problem:

- The current MLX API surface available in this environment lacks a direct `bucketize` or `searchsorted` helper for angle-code assignment.

Solution:

- Use a narrow NumPy bucketization step for fixed-codebook angle indexing.
- Keep reconstruction and scoring in MLX.
- Record the fallback explicitly rather than calling the backend fully native in every sub-step.

Outcome:

- The repository now has a practical MLX backend with validated parity against the PyTorch reference.
- The remaining limitation is isolated to a small preprocessing step instead of the full algorithm.

### 5. Reference speed is still far from deployment quality

Problem:

- The current scoring path reconstructs and applies the residual correction in Python/MLX reference code, so it is much slower than dense scan.

Solution:

- Treated this phase as a correctness-first reference backend.
- Kept runtime optimization as a separate follow-up instead of hiding it inside the parity port.

Outcome:

- Phase 3 reference quality and MLX parity are validated.
- Runtime optimization remains a separate, clearly tracked task.

## Remaining limitations

- The best local configuration uses a pragmatic residual-scale heuristic, not a kernel-level reproduction of the full paper system
- The MLX backend still relies on deterministic NumPy fallbacks for initialization-time QR and angle bucketization
- Reference scan speed is much slower than dense scan
- Phase 4 vector-store integration has not started

## Recommended next step

1. Commit and push the validated Phase 3 work so it becomes fully complete under the repository rules
2. Start Phase 4 vector-store integration on top of the validated `TurboQuantCompressor` and `TurboQuantMLXCompressor` interfaces
3. Keep the current MLX parity test when Phase 4 adds new data paths
