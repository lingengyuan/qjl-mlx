"""
Phase 3 validation script

Validation goals:
  1. compare TURBOQUANTmse and TURBOQUANTprod against existing baselines
  2. verify mse mode (pure PolarQuant) recall >= 2-bit PolarQuant baseline
  3. verify prod mode unbiasedness
  4. record both modes in the results artifact for MLX parity testing
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from polar_quant import PolarQuantCompressor
from qjl_torch import QJLCompressor
from turbo_quant import TurboQuantCompressor, TurboCompressedProd

sys.path.insert(0, str(Path(__file__).parent))
from test_qjl import DOCUMENTS, QUERIES, evaluate_recall, to_serializable


def measure_reconstruction(embeddings, reconstructed):
    return {
        "cosine_mean": float(F.cosine_similarity(reconstructed, embeddings, dim=1).mean().item()),
        "mse": float(torch.mean((reconstructed - embeddings) ** 2).item()),
    }


def benchmark_reference_scan(compressor, doc_emb, query, target_docs=2048, n_runs=25):
    repeat = math.ceil(target_docs / doc_emb.shape[0])
    bench_docs = doc_emb.repeat(repeat, 1)[:target_docs]
    bench_comp = compressor.compress(bench_docs)
    rotated_query = compressor.rotate_query(query)

    for _ in range(3):
        _ = bench_docs @ query
        _ = compressor.inner_product(query, bench_comp)
        _ = compressor.score_rotated_query(rotated_query, bench_comp)

    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = bench_docs @ query
    dense_ms = (time.perf_counter() - t0) / n_runs * 1000

    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = compressor.rotate_query(query)
    rotate_ms = (time.perf_counter() - t0) / n_runs * 1000

    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = compressor.score_rotated_query(rotated_query, bench_comp)
    turbo_ms = (time.perf_counter() - t0) / n_runs * 1000

    return {
        "benchmark_docs": int(bench_docs.shape[0]),
        "dense_scan_ms": dense_ms,
        "query_rotate_ms": rotate_ms,
        "turbo_scan_ms": turbo_ms,
        "scan_speedup": dense_ms / turbo_ms,
    }


def test_prod_unbiasedness(dim, n=500):
    """Verify TURBOQUANTprod inner product estimator is unbiased (Theorem 2)."""
    compressor = TurboQuantCompressor(dim=dim, total_bits=3, mode="prod")
    errors = []
    for _ in range(n):
        q = torch.randn(dim); q /= q.norm()
        k = torch.randn(dim); k /= k.norm()
        true_ip = (q * k).sum().item()
        compressed = compressor.compress(k.unsqueeze(0))
        est_ip = compressor.inner_product(q, compressed).item()
        errors.append(est_ip - true_ip)
    bias = abs(np.mean(errors))
    return {"bias": float(bias), "std": float(np.std(errors)), "passed": bool(bias < 0.05)}


def evaluate_turbo_mode(doc_emb, qry_emb, mode, polar_codebook):
    compressor = TurboQuantCompressor(
        dim=doc_emb.shape[1],
        total_bits=3,
        mode=mode,
        polar_codebook=polar_codebook,
    )
    compressed = compressor.compress(doc_emb)
    reconstructed = compressor.decode(compressed)
    recall, per_query = evaluate_recall(
        doc_emb,
        qry_emb,
        lambda q: compressor.inner_product(q, compressed),
        k=5,
    )

    metrics = {
        "mode": mode,
        "polar_codebook": polar_codebook,
        "bits_per_dim": compressor.theoretical_bits_per_dim(),
        "recall": recall,
        "per_query": per_query,
        "memory_ratio": compressor.packed_memory_ratio(doc_emb, compressed),
        "reference_speed": benchmark_reference_scan(compressor, doc_emb, qry_emb[0]),
    }
    metrics.update(measure_reconstruction(doc_emb, reconstructed))

    # Pack roundtrip for prod mode
    if isinstance(compressed, TurboCompressedProd):
        packed = compressor.pack_qjl_signs(compressed.qjl_signs)
        unpacked = compressor.unpack_qjl_signs(packed)
        metrics["pack_roundtrip"] = bool(torch.equal(unpacked, compressed.qjl_signs))
    else:
        metrics["pack_roundtrip"] = True

    return metrics


def run():
    results = {}
    print("=" * 60)
    print("Phase 3：TurboQuant PyTorch Reference 验证")
    print("  mode=mse → TURBOQUANTmse (Algorithm 1, recommended)")
    print("  mode=prod → TURBOQUANTprod (Algorithm 2, theoretical)")
    print("=" * 60)

    print("\n[1/6] 生成 embeddings...")
    model = SentenceTransformer("BAAI/bge-m3")
    doc_emb = torch.tensor(model.encode(DOCUMENTS, normalize_embeddings=True), dtype=torch.float32)
    qry_emb = torch.tensor(model.encode(QUERIES, normalize_embeddings=True), dtype=torch.float32)
    dim = doc_emb.shape[1]
    print(f"  dim={dim}, docs={len(DOCUMENTS)}, queries={len(QUERIES)}")

    print("\n[2/6] 计算基线...")
    qjl = QJLCompressor(dim=dim)
    qjl_comp = qjl.compress(doc_emb)
    qjl_recall, qjl_per_query = evaluate_recall(
        doc_emb, qry_emb, lambda q: qjl.inner_product(q, qjl_comp), k=5,
    )
    results["qjl_baseline"] = {"recall": qjl_recall, "per_query": qjl_per_query}
    print(f"  QJL 1-bit Recall@5={qjl_recall:.0%}")

    polar_2bit = []
    for codebook in ("analytic", "uniform"):
        polar = PolarQuantCompressor(dim=dim, angle_bits=2, codebook=codebook)
        compressed = polar.compress(doc_emb)
        recall, per_query = evaluate_recall(
            doc_emb, qry_emb, lambda q: polar.inner_product(q, compressed), k=5,
        )
        polar_2bit.append({"codebook": codebook, "recall": recall, "per_query": per_query})
        print(f"  PolarQuant 2-bit {codebook}: {recall:.0%}")
    results["polar_2bit"] = polar_2bit

    print("\n[3/6] TURBOQUANTmse (all bits to PolarQuant)...")
    mse_configs = []
    for polar_codebook in ("analytic", "uniform"):
        metrics = evaluate_turbo_mode(doc_emb, qry_emb, "mse", polar_codebook)
        mse_configs.append(metrics)
        print(
            f"  mse[{polar_codebook:<8}] "
            f"recall={metrics['recall']:.0%}  bits/dim≈{metrics['bits_per_dim']:.2f}"
        )
    results["mse_configs"] = mse_configs

    print("\n[4/6] TURBOQUANTprod (PolarQuant + QJL residual)...")
    prod_configs = []
    for polar_codebook in ("analytic", "uniform"):
        metrics = evaluate_turbo_mode(doc_emb, qry_emb, "prod", polar_codebook)
        prod_configs.append(metrics)
        print(
            f"  prod[{polar_codebook:<8}] "
            f"recall={metrics['recall']:.0%}  bits/dim≈{metrics['bits_per_dim']:.2f}"
        )
    results["prod_configs"] = prod_configs

    print("\n[5/6] TURBOQUANTprod 无偏性验证 ...")
    unbiased = test_prod_unbiasedness(dim)
    results["prod_unbiasedness"] = unbiased
    print(f"  bias={unbiased['bias']:.4f}  std={unbiased['std']:.4f}  {'✅' if unbiased['passed'] else '⚠️'}")

    print("\n[6/6] 汇总...")
    best_polar_2bit = max(results["polar_2bit"], key=lambda item: item["recall"])
    results["best_polar_2bit"] = best_polar_2bit
    best_mse = max(mse_configs, key=lambda item: item["recall"])
    best_prod = max(prod_configs, key=lambda item: item["recall"])
    results["turbo_best_mse"] = best_mse
    results["turbo_best_prod"] = best_prod

    results["phase3_reference_passed"] = bool(
        best_mse["pack_roundtrip"]
        and best_mse["bits_per_dim"] <= 3.5
        and best_mse["recall"] >= best_polar_2bit["recall"]
        and unbiased["passed"]
    )

    Path("results").mkdir(exist_ok=True)
    with open("results/phase3_turbo.json", "w") as f:
        json.dump(to_serializable(results), f, indent=2)

    print("\n" + "=" * 60)
    print(f"  QJL baseline R@5: {results['qjl_baseline']['recall']:.0%}")
    print(f"  best 2-bit PolarQuant R@5: {best_polar_2bit['recall']:.0%}")
    print(f"  TURBOQUANTmse best R@5: {best_mse['recall']:.0%} ({best_mse['polar_codebook']}) bits/dim={best_mse['bits_per_dim']:.2f}")
    print(f"  TURBOQUANTprod best R@5: {best_prod['recall']:.0%} ({best_prod['polar_codebook']}) bits/dim={best_prod['bits_per_dim']:.2f}")
    print(f"  prod unbiased: {'✅' if unbiased['passed'] else '⚠️'} (bias={unbiased['bias']:.4f})")
    print(
        f"\n  {'✅ Phase 3 reference passed.' if results['phase3_reference_passed'] else '⚠️ Phase 3 reference needs review.'}"
    )


if __name__ == "__main__":
    run()
