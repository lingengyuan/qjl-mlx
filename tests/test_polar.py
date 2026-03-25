"""
Phase 2 validation script

Validation goals:
  1. verify PolarQuant encode/decode works end-to-end
  2. compare 2-bit PolarQuant against the existing 1-bit QJL baseline
  3. measure reconstruction quality, recall, and packed memory ratio
  4. confirm angle-code packing roundtrips correctly

Notes:
  - unlike QJL, PolarQuant is not evaluated via an unbiased estimator test
  - this is a PyTorch reference validation, not an optimized kernel benchmark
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

sys.path.insert(0, str(Path(__file__).parent))
from test_qjl import DOCUMENTS, QUERIES, evaluate_recall, to_serializable


def measure_reconstruction(embeddings, reconstructed):
    return {
        "cosine_mean": float(F.cosine_similarity(reconstructed, embeddings, dim=1).mean().item()),
        "mse": float(torch.mean((reconstructed - embeddings) ** 2).item()),
    }


def benchmark_reference_scan(compressor, doc_emb, query, target_docs=4096, n_runs=50):
    repeat = math.ceil(target_docs / doc_emb.shape[0])
    bench_docs = doc_emb.repeat(repeat, 1)[:target_docs]
    bench_comp = compressor.compress(bench_docs)
    rotated_query = compressor.rotate_query(query)

    for _ in range(5):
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
    polar_ms = (time.perf_counter() - t0) / n_runs * 1000

    return {
        "benchmark_docs": int(bench_docs.shape[0]),
        "dense_scan_ms": dense_ms,
        "query_rotate_ms": rotate_ms,
        "polar_scan_ms": polar_ms,
        "scan_speedup": dense_ms / polar_ms,
    }


def evaluate_polar_configuration(doc_emb, qry_emb, angle_bits, codebook):
    compressor = PolarQuantCompressor(dim=doc_emb.shape[1], angle_bits=angle_bits, codebook=codebook)
    compressed = compressor.compress(doc_emb)
    reconstructed = compressor.decode(compressed)
    packed_codes = compressor.pack_codes(compressed.angle_codes)
    unpacked_codes = compressor.unpack_codes(packed_codes, compressed.angle_codes.shape[1])
    recall, per_query = evaluate_recall(
        doc_emb,
        qry_emb,
        lambda q: compressor.inner_product(q, compressed),
        k=5,
    )

    metrics = {
        "angle_bits": angle_bits,
        "codebook": codebook,
        "bits_per_dim": compressor.theoretical_bits_per_dim(),
        "recall": recall,
        "per_query": per_query,
        "pack_roundtrip": bool(torch.equal(unpacked_codes, compressed.angle_codes)),
        "memory_ratio": compressor.packed_memory_ratio(doc_emb, compressed),
        "reference_speed": benchmark_reference_scan(compressor, doc_emb, qry_emb[0]),
    }
    metrics.update(measure_reconstruction(doc_emb, reconstructed))
    return metrics


def run():
    results = {}
    print("=" * 60)
    print("Phase 2：PolarQuant PyTorch 版验证")
    print("=" * 60)

    print("\n[1/5] 生成 embeddings（沿用 Phase 1 语料）...")
    model = SentenceTransformer("BAAI/bge-m3")
    doc_emb = torch.tensor(model.encode(DOCUMENTS, normalize_embeddings=True), dtype=torch.float32)
    qry_emb = torch.tensor(model.encode(QUERIES, normalize_embeddings=True), dtype=torch.float32)
    dim = doc_emb.shape[1]
    print(f"  dim={dim}, docs={len(DOCUMENTS)}, queries={len(QUERIES)}")

    print("\n[2/5] 计算 QJL baseline...")
    qjl = QJLCompressor(dim=dim)
    qjl_comp = qjl.compress(doc_emb)
    qjl_recall, qjl_per_query = evaluate_recall(
        doc_emb,
        qry_emb,
        lambda q: qjl.inner_product(q, qjl_comp),
        k=5,
    )
    results["qjl_baseline"] = {
        "recall": qjl_recall,
        "per_query": qjl_per_query,
    }
    print(f"  QJL 1-bit Recall@5={qjl_recall:.0%}")

    print("\n[3/5] 比较 2-bit codebook...")
    codebook_comparison = []
    for codebook in ("uniform", "analytic"):
        metrics = evaluate_polar_configuration(doc_emb, qry_emb, angle_bits=2, codebook=codebook)
        codebook_comparison.append(metrics)
        print(
            f"  {codebook:<8}  recall={metrics['recall']:.0%}  "
            f"cos={metrics['cosine_mean']:.3f}  bits/dim≈{metrics['bits_per_dim']:.2f}"
        )
    results["codebook_comparison_2bit"] = codebook_comparison

    print("\n[4/5] PolarQuant bit sweep...")
    polar_sweep = []
    for angle_bits in (2, 3, 4):
        metrics = evaluate_polar_configuration(doc_emb, qry_emb, angle_bits=angle_bits, codebook="analytic")
        polar_sweep.append(metrics)
        print(
            f"  {angle_bits}-bit analytic  recall={metrics['recall']:.0%}  "
            f"cos={metrics['cosine_mean']:.3f}  memory={metrics['memory_ratio']:.1f}x"
        )
    results["polar_sweep"] = polar_sweep
    results["polar_default"] = next(item for item in polar_sweep if item["angle_bits"] == 2)
    results["polar_best_recall"] = max(polar_sweep, key=lambda item: item["recall"])
    results["polar_best_reconstruction"] = max(polar_sweep, key=lambda item: item["cosine_mean"])

    print("\n[5/5] 保存结果并总结...")
    qjl_gap = results["qjl_baseline"]["recall"] - results["polar_default"]["recall"]
    results["polar_default"]["qjl_gap"] = qjl_gap
    results["phase2_passed"] = bool(
        results["polar_default"]["pack_roundtrip"]
        and results["polar_default"]["memory_ratio"] >= 12
        and results["polar_default"]["recall"] >= 0.8
        and qjl_gap <= 0.1
    )

    Path("results").mkdir(exist_ok=True)
    with open("results/phase2_polar.json", "w") as f:
        json.dump(to_serializable(results), f, indent=2)

    print(f"  2-bit default recall: {results['polar_default']['recall']:.0%}")
    print(f"  2-bit default cosine: {results['polar_default']['cosine_mean']:.3f}")
    print(f"  2-bit default memory: {results['polar_default']['memory_ratio']:.1f}x")
    print(f"  QJL recall gap: {qjl_gap:.0%}")
    print(
        f"  best recall config: {results['polar_best_recall']['angle_bits']}-bit "
        f"({results['polar_best_recall']['recall']:.0%})"
    )

    print("\n" + "=" * 60)
    print(f"  QJL baseline R@5: {results['qjl_baseline']['recall']:.0%}")
    print(
        f"  PolarQuant 2-bit R@5: {results['polar_default']['recall']:.0%} "
        f"{'✅' if results['polar_default']['recall'] >= 0.8 else '⚠️'}"
    )
    print(
        f"  pack roundtrip: {'✅' if results['polar_default']['pack_roundtrip'] else '❌'}"
    )
    print(
        f"  memory ratio: {results['polar_default']['memory_ratio']:.1f}x "
        f"{'✅' if results['polar_default']['memory_ratio'] >= 12 else '⚠️'}"
    )
    print(
        f"\n  {'✅ Phase 2 通过！下一步：PolarQuant + QJL 组成 TurboQuant。' if results['phase2_passed'] else '⚠️ Phase 2 结果可用，但仍需记录限制。'}"
    )


if __name__ == "__main__":
    run()
