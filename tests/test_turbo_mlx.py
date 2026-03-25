"""
Phase 3 MLX validation script

This script checks whether the MLX backend matches the PyTorch TurboQuant
reference closely enough to treat the MLX port as the validated Phase 3 backend.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from turbo_quant import TurboQuantCompressor
from turbo_quant_mlx import TurboQuantMLXCompressor

sys.path.insert(0, str(Path(__file__).parent))
from test_qjl import DOCUMENTS, QUERIES, to_serializable


def run():
    results = {}
    print("=" * 60)
    print("Phase 3：TurboQuant MLX Backend 验证")
    print("=" * 60)

    model = SentenceTransformer("BAAI/bge-m3")
    doc_emb = model.encode(DOCUMENTS, normalize_embeddings=True).astype(np.float32)
    qry_emb = model.encode(QUERIES, normalize_embeddings=True).astype(np.float32)
    doc_torch = torch.tensor(doc_emb)
    qry_torch = torch.tensor(qry_emb)
    doc_mx = mx.array(doc_emb)
    qry_mx = mx.array(qry_emb)

    print("\nChecking MLX default rotation initialization ...")
    mlx_default = TurboQuantMLXCompressor(dim=doc_emb.shape[1], total_bits=3)
    default_rotation = np.array(mlx_default.S)
    orthogonality_error = float(
        np.max(
            np.abs(
                default_rotation.T @ default_rotation
                - np.eye(default_rotation.shape[0], dtype=np.float32)
            )
        )
    )
    results["default_mlx_rotation"] = {
        "orthogonality_max_abs_error": orthogonality_error,
        "passed": bool(orthogonality_error < 1e-4),
    }
    print(
        f"  orthogonality max abs error={orthogonality_error:.6f}  "
        f"{'✅' if results['default_mlx_rotation']['passed'] else '⚠️'}"
    )

    configs = [
        ("analytic", "rms"),
        ("uniform", "rms"),
    ]
    comparisons = []

    for codebook, residual_scale_mode in configs:
        print(f"\nComparing {codebook} + {residual_scale_mode} ...")
        torch_ref = TurboQuantCompressor(
            dim=doc_torch.shape[1],
            total_bits=3,
            polar_codebook=codebook,
            residual_scale_mode=residual_scale_mode,
        )
        torch_comp = torch_ref.compress(doc_torch)
        mlx_ref = TurboQuantMLXCompressor(
            dim=doc_emb.shape[1],
            total_bits=3,
            polar_codebook=codebook,
            residual_scale_mode=residual_scale_mode,
            rotation_matrix=torch_ref.polar.S.cpu().numpy(),
        )
        mlx_comp = mlx_ref.compress(doc_mx)

        torch_scores = []
        mlx_scores = []
        recall_match = True
        for i in range(len(QUERIES)):
            score_torch = torch_ref.inner_product(qry_torch[i], torch_comp).detach().cpu().numpy()
            score_mlx = np.array(mlx_ref.inner_product(qry_mx[i], mlx_comp))
            torch_scores.append(score_torch)
            mlx_scores.append(score_mlx)
            torch_top = set(np.argsort(score_torch)[-5:].tolist())
            mlx_top = set(np.argsort(score_mlx)[-5:].tolist())
            recall_match = recall_match and torch_top == mlx_top

        torch_scores = np.stack(torch_scores)
        mlx_scores = np.stack(mlx_scores)
        diff = np.abs(torch_scores - mlx_scores)

        row = {
            "polar_codebook": codebook,
            "residual_scale_mode": residual_scale_mode,
            "score_max_abs_diff": float(diff.max()),
            "score_mean_abs_diff": float(diff.mean()),
            "recall_match": bool(recall_match),
            "bits_per_dim": mlx_ref.theoretical_bits_per_dim(),
        }
        comparisons.append(row)
        print(
            f"  max diff={row['score_max_abs_diff']:.6f}  "
            f"mean diff={row['score_mean_abs_diff']:.6f}  "
            f"recall match={'✅' if row['recall_match'] else '⚠️'}"
        )

    results["comparisons"] = comparisons
    results["mlx_backend_passed"] = bool(
        results["default_mlx_rotation"]["passed"]
        and
        all(item["recall_match"] for item in comparisons)
        and all(item["score_max_abs_diff"] < 1e-4 for item in comparisons)
    )

    Path("results").mkdir(exist_ok=True)
    with open("results/phase3_turbo_mlx.json", "w") as f:
        json.dump(to_serializable(results), f, indent=2)

    print("\n" + "=" * 60)
    print(
        f"  {'✅ MLX backend matches the PyTorch reference.' if results['mlx_backend_passed'] else '⚠️ MLX backend still deviates from the PyTorch reference.'}"
    )


if __name__ == "__main__":
    run()
