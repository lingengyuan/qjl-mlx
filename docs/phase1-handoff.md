# Phase 1 Handoff - QJL PyTorch Baseline

## Phase goal

Implement and validate a pure PyTorch reference for QJL so the project has a correct Phase 1 baseline before moving to PolarQuant and full TurboQuant.

Per the roadmap, Phase 1 is **pure QJL validation**, not full TurboQuant.

## Completion status

- Phase 1 is **engineering complete**.
- GitHub repository published: `https://github.com/lingengyuan/qjl-mlx`
- Phase 1 is **fully complete** against the original "today" checklist.

This distinction mattered during execution:

- `engineering complete`: local code, validation, results, and handoff are ready
- `fully complete`: GitHub publication step is also done

## Completed work

- Implemented the Phase 1 PyTorch QJL compressor in `src/qjl_torch.py`
- Added validation workflow in `tests/test_qjl.py`
- Generated Phase 1 results in `results/phase1_qjl.json`
- Clarified current roadmap status in `README.md`
- Added hybrid-QJL diagnostics so the repository can explain why the near-3-bit path underperforms
- Added bit packing roundtrip verification
- Reworked the reference benchmark so it is less misleading on tiny datasets

## Main files and artifacts

- `src/qjl_torch.py`
- `tests/test_qjl.py`
- `results/phase1_qjl.json`
- `README.md`
- `AGENTS.md`
- `docs/phase1-handoff.md`

## Validation run

Command:

```bash
python -m compileall src tests
python tests/test_qjl.py
```

Key results:

- unbiasedness: `true`
- 1-bit `Recall@5`: `88%`
- near-3-bit global hybrid (`64` outliers, `~2.94 bits/dim`): `60%`
- best global hybrid tested (`256` outliers, `8.75 bits/dim`): `88%`
- best per-vector diagnostic tested (`256` outliers, `11.5 bits/dim`): `92%`
- bit packing roundtrip: `pass`
- memory compression ratio: `32x`
- reference scan speedup on repeated 8192-doc benchmark: `1.01x`

## Problems encountered and solutions

### 1. The previous "3-bit" QJL path looked broken

Problem:

- The earlier Phase 1 script reported that the hybrid 3-bit path had much worse recall than 1-bit QJL.

What was happening:

- The repository was treating one hybrid configuration as if it were a universal pass/fail signal.
- Under a near-`3 bits/dim` global outlier budget, hybrid QJL recall was poor on this toy benchmark.
- That does **not** mean core QJL is incorrect.

Solution:

- Split hybrid evaluation into two modes:
  - `global`: shared outlier dimensions, closer to a fixed storage budget
  - `per_vector`: per-vector outliers, used as a diagnostic upper bound
- Added explicit `bits_per_dim` reporting so recall can be interpreted against actual storage cost.

Outcome:

- We now know the Phase 1 blocker is not baseline QJL correctness.
- The real limitation is strict-budget hybrid QJL quality, which supports moving to PolarQuant rather than overfitting the Phase 1 diagnostic.

### 2. The speed benchmark was misleading

Problem:

- The earlier benchmark used a tiny corpus and reported QJL slower than dense scan, which was not a useful signal for roadmap decisions.

Solution:

- Reworked the benchmark to use a repeated 8192-document scan.
- Separated dense scan time, query rotation time, and QJL scan time.
- Labeled the benchmark clearly as a **PyTorch reference** measurement, not an MLX or bitwise-kernel result.

Outcome:

- The benchmark now shows the reference scan is roughly parity (`1.01x`) rather than obviously worse.
- Real speed work still belongs to the MLX / bit-packed implementation phases.

### 3. Bit packing had no correctness guard

Problem:

- `pack_bits` and `unpack_bits` existed, but the validation flow did not confirm roundtrip correctness.

Solution:

- Added explicit pack/unpack roundtrip validation to the Phase 1 test script.

Outcome:

- Bit packing now has a concrete correctness check in the standard validation path.

### 4. Phase status was ambiguous

Problem:

- The repository did not distinguish between algorithm completion and publish/release completion.

Solution:

- Added status clarification in `README.md`
- Added repository rules in `AGENTS.md`
- Recorded the engineering-vs-publication distinction in this handoff

Outcome:

- The next agent should not claim a phase is complete unless both the technical and publication obligations are clear.

## Remaining limitations

- PolarQuant is not implemented yet
- TurboQuant is not implemented yet
- MLX-native kernels are not implemented yet
- The benchmark is still a small-scale reference benchmark, not a production retrieval benchmark

## Recommended next step

1. Start Phase 2 with `src/polar_quant.py` and `tests/test_polar.py`.
2. Keep the Phase 1 handoff updated only if a Phase 1 bug is later discovered.
