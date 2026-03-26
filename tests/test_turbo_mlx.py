"""
Phase 3 MLX validation script

Tests that the MLX backend matches the PyTorch TurboQuant reference for
both TURBOQUANTmse (Algorithm 1) and TURBOQUANTprod (Algorithm 2).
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


def compare_mode(doc_emb, qry_emb, doc_torch, qry_torch, doc_mx, qry_mx,
                 mode, codebook):
    """Compare PyTorch vs MLX for a given mode and codebook."""
    torch_ref = TurboQuantCompressor(
        dim=doc_torch.shape[1],
        total_bits=3,
        mode=mode,
        polar_codebook=codebook,
    )
    torch_comp = torch_ref.compress(doc_torch)

    # Build MLX compressor with same rotation matrices
    mlx_kwargs = dict(
        dim=doc_emb.shape[1],
        total_bits=3,
        mode=mode,
        polar_codebook=codebook,
        rotation_matrix=torch_ref.polar.S.cpu().numpy(),
    )
    if mode == "prod":
        mlx_kwargs["qjl_rotation_matrix"] = torch_ref.S_qjl.cpu().numpy()
    mlx_ref = TurboQuantMLXCompressor(**mlx_kwargs)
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

    return {
        "mode": mode,
        "polar_codebook": codebook,
        "score_max_abs_diff": float(diff.max()),
        "score_mean_abs_diff": float(diff.mean()),
        "recall_match": bool(recall_match),
        "bits_per_dim_torch": torch_ref.theoretical_bits_per_dim(),
        "bits_per_dim_mlx": mlx_ref.theoretical_bits_per_dim(),
    }


def run():
    results = {}
    print("=" * 60)
    print("Phase 3：TurboQuant MLX Backend 验证")
    print("  Testing both TURBOQUANTmse and TURBOQUANTprod")
    print("=" * 60)

    model = SentenceTransformer("BAAI/bge-m3")
    doc_emb = model.encode(DOCUMENTS, normalize_embeddings=True).astype(np.float32)
    qry_emb = model.encode(QUERIES, normalize_embeddings=True).astype(np.float32)
    doc_torch = torch.tensor(doc_emb)
    qry_torch = torch.tensor(qry_emb)
    doc_mx = mx.array(doc_emb)
    qry_mx = mx.array(qry_emb)

    print("\nChecking MLX default rotation initialization ...")
    mlx_default = TurboQuantMLXCompressor(dim=doc_emb.shape[1], total_bits=3, mode="mse")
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

    comparisons = []
    test_configs = [
        ("mse", "analytic"),
        ("mse", "uniform"),
        ("prod", "analytic"),
        ("prod", "uniform"),
    ]

    for mode, codebook in test_configs:
        print(f"\nComparing {mode} + {codebook} ...")
        row = compare_mode(doc_emb, qry_emb, doc_torch, qry_torch, doc_mx, qry_mx,
                           mode, codebook)
        comparisons.append(row)
        print(
            f"  max diff={row['score_max_abs_diff']:.6f}  "
            f"mean diff={row['score_mean_abs_diff']:.6f}  "
            f"recall match={'✅' if row['recall_match'] else '⚠️'}  "
            f"bits/dim={row['bits_per_dim_torch']:.3f}"
        )

    results["comparisons"] = comparisons
    results["mlx_backend_passed"] = bool(
        results["default_mlx_rotation"]["passed"]
        and all(item["recall_match"] for item in comparisons)
        and all(item["score_max_abs_diff"] < 1e-4 for item in comparisons)
    )

    Path("results").mkdir(exist_ok=True)
    with open("results/phase3_turbo_mlx.json", "w") as f:
        json.dump(to_serializable(results), f, indent=2)

    print("\n" + "=" * 60)
    print(
        f"  {'✅ MLX backend matches PyTorch for both mse and prod modes.' if results['mlx_backend_passed'] else '⚠️ MLX backend deviates from PyTorch reference.'}"
    )


if __name__ == "__main__":
    run()
