"""
Phase 3 validation script

Validation goals:
  1. compare a TurboQuant reference composition against the existing baselines
  2. check whether the residual correction improves the 2-bit PolarQuant base
  3. record both the paper-aligned and the best local configuration
  4. write the PyTorch reference artifact that the MLX parity test builds on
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
from turbo_quant import TurboQuantCompressor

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


def evaluate_turbo_configuration(doc_emb, qry_emb, polar_codebook, residual_scale_mode):
    compressor = TurboQuantCompressor(
        dim=doc_emb.shape[1],
        total_bits=3,
        polar_codebook=polar_codebook,
        residual_scale_mode=residual_scale_mode,
    )
    compressed = compressor.compress(doc_emb)
    reconstructed = compressor.decode(compressed)
    packed_signs = compressor.pack_residual_signs(compressed.residual_signs)
    unpacked_signs = compressor.unpack_residual_signs(packed_signs)
    recall, per_query = evaluate_recall(
        doc_emb,
        qry_emb,
        lambda q: compressor.inner_product(q, compressed),
        k=5,
    )

    metrics = {
        "polar_codebook": polar_codebook,
        "residual_scale_mode": residual_scale_mode,
        "bits_per_dim": compressor.theoretical_bits_per_dim(),
        "recall": recall,
        "per_query": per_query,
        "pack_roundtrip": bool(torch.equal(unpacked_signs, compressed.residual_signs)),
        "memory_ratio": compressor.packed_memory_ratio(doc_emb, compressed),
        "reference_speed": benchmark_reference_scan(compressor, doc_emb, qry_emb[0]),
    }
    metrics.update(measure_reconstruction(doc_emb, reconstructed))
    return metrics


def run():
    results = {}
    print("=" * 60)
    print("Phase 3：TurboQuant PyTorch Reference 验证")
    print("=" * 60)

    print("\n[1/5] 生成 embeddings...")
    model = SentenceTransformer("BAAI/bge-m3")
    doc_emb = torch.tensor(model.encode(DOCUMENTS, normalize_embeddings=True), dtype=torch.float32)
    qry_emb = torch.tensor(model.encode(QUERIES, normalize_embeddings=True), dtype=torch.float32)
    dim = doc_emb.shape[1]
    print(f"  dim={dim}, docs={len(DOCUMENTS)}, queries={len(QUERIES)}")

    print("\n[2/5] 计算基线...")
    qjl = QJLCompressor(dim=dim)
    qjl_comp = qjl.compress(doc_emb)
    qjl_recall, qjl_per_query = evaluate_recall(
        doc_emb,
        qry_emb,
        lambda q: qjl.inner_product(q, qjl_comp),
        k=5,
    )
    results["qjl_baseline"] = {"recall": qjl_recall, "per_query": qjl_per_query}
    print(f"  QJL 1-bit Recall@5={qjl_recall:.0%}")

    polar_2bit = []
    for codebook in ("analytic", "uniform"):
        polar = PolarQuantCompressor(dim=dim, angle_bits=2, codebook=codebook)
        compressed = polar.compress(doc_emb)
        recall, per_query = evaluate_recall(
            doc_emb,
            qry_emb,
            lambda q: polar.inner_product(q, compressed),
            k=5,
        )
        polar_2bit.append({"codebook": codebook, "recall": recall, "per_query": per_query})
        print(f"  PolarQuant 2-bit {codebook}: {recall:.0%}")
    results["polar_2bit"] = polar_2bit

    print("\n[3/5] 比较 TurboQuant 组合方式...")
    turbo_configs = []
    for polar_codebook in ("analytic", "uniform"):
        for residual_scale_mode in ("rms", "mean_abs"):
            metrics = evaluate_turbo_configuration(doc_emb, qry_emb, polar_codebook, residual_scale_mode)
            turbo_configs.append(metrics)
            print(
                f"  turbo[{polar_codebook:<8}|{residual_scale_mode:<8}] "
                f"recall={metrics['recall']:.0%}  bits/dim≈{metrics['bits_per_dim']:.2f}"
            )
    results["turbo_configs"] = turbo_configs
    results["turbo_paper_aligned"] = next(
        item
        for item in turbo_configs
        if item["polar_codebook"] == "analytic" and item["residual_scale_mode"] == "rms"
    )
    results["turbo_best"] = max(turbo_configs, key=lambda item: item["recall"])

    print("\n[4/5] 汇总改进...")
    best_polar_2bit = max(results["polar_2bit"], key=lambda item: item["recall"])
    results["best_polar_2bit"] = best_polar_2bit
    results["turbo_best"]["gain_vs_best_polar_2bit"] = (
        results["turbo_best"]["recall"] - best_polar_2bit["recall"]
    )
    results["turbo_paper_aligned"]["gain_vs_analytic_2bit"] = (
        results["turbo_paper_aligned"]["recall"]
        - next(item["recall"] for item in results["polar_2bit"] if item["codebook"] == "analytic")
    )
    results["mlx_validation_artifact"] = "results/phase3_turbo_mlx.json"
    results["phase3_reference_passed"] = bool(
        results["turbo_best"]["pack_roundtrip"]
        and results["turbo_best"]["memory_ratio"] >= 10
        and results["turbo_best"]["bits_per_dim"] <= 3.1
        and results["turbo_best"]["recall"] >= best_polar_2bit["recall"]
    )

    print(
        f"  best turbo gain vs best 2-bit polar: "
        f"{results['turbo_best']['gain_vs_best_polar_2bit']:.0%}"
    )
    print(
        f"  paper-aligned gain vs analytic 2-bit polar: "
        f"{results['turbo_paper_aligned']['gain_vs_analytic_2bit']:.0%}"
    )

    print("\n[5/5] 保存结果并总结...")
    Path("results").mkdir(exist_ok=True)
    with open("results/phase3_turbo.json", "w") as f:
        json.dump(to_serializable(results), f, indent=2)

    print(
        f"  best config: {results['turbo_best']['polar_codebook']} + "
        f"{results['turbo_best']['residual_scale_mode']} "
        f"= {results['turbo_best']['recall']:.0%}"
    )
    print(
        f"  paper-aligned config: {results['turbo_paper_aligned']['recall']:.0%}"
    )
    print(
        f"  MLX parity artifact: {results['mlx_validation_artifact']}"
    )

    print("\n" + "=" * 60)
    print(f"  QJL baseline R@5: {results['qjl_baseline']['recall']:.0%}")
    print(f"  best 2-bit PolarQuant R@5: {best_polar_2bit['recall']:.0%}")
    print(
        f"  TurboQuant best R@5: {results['turbo_best']['recall']:.0%} "
        f"{'✅' if results['phase3_reference_passed'] else '⚠️'}"
    )
    print(
        f"  bits/dim: {results['turbo_best']['bits_per_dim']:.2f} "
        f"{'✅' if results['turbo_best']['bits_per_dim'] <= 3.1 else '⚠️'}"
    )
    print(
        f"\n  {'✅ Phase 3 reference 通过；MLX backend 见单独对照验证。' if results['phase3_reference_passed'] else '⚠️ Phase 3 reference 结果可用，但仍需记录限制。'}"
    )


if __name__ == "__main__":
    run()
