# Phase 2 Handoff - PolarQuant PyTorch Reference

## Phase goal

Implement a PyTorch reference for PolarQuant so the project has the low-bit base quantizer needed before composing full TurboQuant (`PolarQuant + QJL`) in Phase 3.

Per the roadmap, Phase 2 focuses on:

- recursive polar transformation
- fixed angle quantization after random rotation
- decode / approximate inner-product scoring
- comparison against the existing QJL baseline

## Completion status

- Phase 2 is **complete** in the local repository state.
- Validation, results, and handoff documentation are all updated.
- The next roadmap step is `Phase 3: TurboQuant + MLX native`.

## Completed work

- Added `src/polar_quant.py`
- Implemented recursive polar transformation with:
  - shared random orthogonal preconditioning
  - per-level fixed angle codebooks
  - approximate decode in rotated and original space
  - angle-code packing and unpacking
- Added `tests/test_polar.py`
- Generated `results/phase2_polar.json`
- Updated project roadmap and status in `README.md`

## Main files and artifacts

- `src/polar_quant.py`
- `tests/test_polar.py`
- `results/phase2_polar.json`
- `docs/phase2-handoff.md`
- `README.md`

## Validation run

Command:

```bash
python -m compileall src tests
python tests/test_polar.py
```

Key results:

- QJL 1-bit baseline `Recall@5`: `88%`
- PolarQuant 2-bit analytic `Recall@5`: `84%`
- PolarQuant 2-bit uniform `Recall@5`: `88%`
- PolarQuant 3-bit analytic `Recall@5`: `92%`
- PolarQuant 4-bit analytic `Recall@5`: `100%`
- PolarQuant 2-bit analytic reconstruction cosine: `0.889`
- PolarQuant 2-bit analytic packed memory ratio: `15.8x`
- angle-code pack roundtrip: `pass`

## Problems encountered and solutions

### 1. The roadmap summary was not detailed enough for codebook design

Problem:

- The plan described recursive polar transformation, but not the exact angle domains and distributions needed to build a fixed codebook.

Solution:

- Verified the paper text and encoded the key details in the implementation:
  - level 1 angles are in `[0, 2π)`
  - deeper levels are in `[0, π/2]`
  - deeper-level angle densities are analytic and concentrated
- Implemented an `analytic` codebook mode derived from the paper's per-level angle distribution, alongside a `uniform` diagnostic reference.

Outcome:

- The repository now contains a paper-aligned Phase 2 reference rather than only a heuristic discretization.

### 2. Better reconstruction did not automatically mean better toy-benchmark recall

Problem:

- On the local retrieval benchmark, the paper-aligned `analytic` 2-bit codebook produced better reconstruction cosine than the `uniform` codebook, but slightly lower `Recall@5`.

Solution:

- Kept `analytic` as the default reference because it is closer to the paper and gives better reconstruction fidelity.
- Recorded `uniform` as a diagnostic comparison in `results/phase2_polar.json` instead of silently choosing the higher toy-benchmark recall.

Outcome:

- Phase 2 remains honest about the tradeoff:
  - `analytic` is the paper-aligned default
  - `uniform` can outperform it on this tiny benchmark
  - Phase 3 should evaluate the full composition rather than overfit to this one retrieval set

### 3. Reference speed is much slower than dense scan

Problem:

- The PyTorch reference implementation reconstructs vectors during scoring, so its scan speed is much slower than the dense baseline.

Solution:

- Explicitly labeled the timing in the results as a **reference** path.
- Kept the implementation focused on correctness, compression, and retrieval quality.

Outcome:

- Phase 2 is suitable as an algorithmic baseline.
- Real throughput work is still deferred to TurboQuant composition and MLX / kernel optimization in Phase 3.

## Remaining limitations

- The current scoring path reconstructs vectors on demand and is not runtime-optimized
- The analytic codebook is numerically generated, not a hand-tuned kernel implementation
- TurboQuant residual correction is not implemented yet
- MLX-native kernels are not implemented yet

## Recommended next step

1. Implement `src/turbo_quant.py`
2. Compose `PolarQuant` residuals with `QJL` correction
3. Add `tests/test_turbo.py`
4. Then begin the MLX-native path once the Phase 3 reference is correct
