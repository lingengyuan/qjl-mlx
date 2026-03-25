"""
Phase 1 验证脚本

验证内容：
  1. 无偏性（数学保证验证）
  2. 1-bit Recall@5
  3. hybrid QJL（global / per-vector）tradeoff 诊断
  4. bit packing 正确性 + 内存压缩比
  5. 纯 PyTorch reference 扫描速度

基线预期：
  - 无偏性通过（bias < 0.05）
  - 1-bit Recall@5 ≥ 80%
  - pack_bits 压缩比 ≥ 20x

说明：
  - 当前仓库的目标是先把 Phase 1（纯 QJL）做扎实，再进入 PolarQuant / TurboQuant。
  - hybrid QJL 的 3-bit 路径会输出 tradeoff 结果，但不再把“单一配置必须过线”当成唯一结论。
  - 速度结果仅代表纯 PyTorch reference；真正的吞吐优化要等 bitwise kernel / MLX 版本。
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from qjl_torch import QJLCompressor


DOCUMENTS = [
    "MiniMind 是从零开始训练的 26M 参数中文小型语言模型",
    "autoresearch 让 AI agent 自主迭代 LLM 训练，过夜找到最优配置",
    "DocFlow 是基于 RAG 的本地知识库，支持 PDF 和 Markdown 检索",
    "TurboQuant 是 Google Research 的极低精度 KV cache 量化算法",
    "BGE-M3 是 BAAI 发布的中英混合 embedding 模型，维度 1024",
    "Muon 利用 Newton-Schulz 正交化，训练速度比 AdamW 更快",
    "llama2.c 用 700 行 C 代码实现完整 LLM 推理，零依赖部署",
    "Koe 是基于 Rust + Tauri 的本地语音输入，支持 Silero VAD",
    "SFT 监督微调让预训练模型学会对话格式",
    "QJL 算法核心：JL 变换让坐标近独立，sign bit 无偏估计内积",
    "PolarQuant 将向量转极坐标，角度分布集中，消除量化常数",
    "TurboQuant 3-bit = PolarQuant 2-bit + QJL 1-bit 残差纠错",
    "MLX 是 Apple 为 Apple Silicon 设计的 ML 框架，统一内存零拷贝",
    "KV cache 随上下文长度线性增长，是 LLM 推理的主要内存瓶颈",
    "RAG 系统的核心是向量检索质量，Reranker 精排能显著提升效果",
]

QUERIES = [
    "如何训练小型语言模型",
    "向量量化压缩方法",
    "KV cache 内存优化",
    "Apple Silicon 机器学习",
    "本地 RAG 检索系统",
]


def test_unbiasedness(compressor, n=500):
    """验证 QJL 内积估计的无偏性（核心数学保证）"""
    errors = []
    dim = compressor.dim
    for _ in range(n):
        q = torch.randn(dim); q /= q.norm()
        k = torch.randn(dim); k /= k.norm()
        true_ip = (q * k).sum().item()
        k_comp = compressor.compress(k.unsqueeze(0))
        est_ip = compressor.inner_product(q, k_comp).item()
        errors.append(est_ip - true_ip)
    bias = abs(np.mean(errors))
    print(f"  bias={bias:.4f}（应 < 0.05），std={np.std(errors):.4f}")
    return bias < 0.05


def evaluate_recall(doc_emb, qry_emb, scorer, k=5):
    per_query = []
    for i in range(len(QUERIES)):
        q = qry_emb[i]
        base = set((doc_emb @ q).topk(k).indices.tolist())
        top = set(scorer(q).topk(k).indices.tolist())
        per_query.append(len(base & top) / k)
    return float(np.mean(per_query)), per_query


def benchmark_reference_scan(compressor, doc_emb, query, target_docs=8192, n_runs=200):
    repeat = math.ceil(target_docs / doc_emb.shape[0])
    bench_docs = doc_emb.repeat(repeat, 1)[:target_docs]
    bench_comp = compressor.compress(bench_docs)
    q_rotated = compressor.rotate_query(query)

    for _ in range(10):
        _ = bench_docs @ query
        _ = compressor.inner_product(query, bench_comp)
        _ = bench_comp @ q_rotated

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
        _ = bench_comp @ q_rotated
    qjl_scan_ms = (time.perf_counter() - t0) / n_runs * 1000

    return {
        "benchmark_docs": int(bench_docs.shape[0]),
        "dense_scan_ms": dense_ms,
        "query_rotate_ms": rotate_ms,
        "qjl_scan_ms": qjl_scan_ms,
        "scan_speedup": dense_ms / qjl_scan_ms,
    }


def to_serializable(value):
    if isinstance(value, dict):
        return {k: to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def run():
    results = {}
    print("=" * 60)
    print("Phase 1：QJL PyTorch 版验证（纯 QJL，非完整 TurboQuant）")
    print("=" * 60)

    # 1. 生成 embeddings
    print("\n[1/5] 生成 embeddings（首次下载 BGE-M3 约 2GB）...")
    model = SentenceTransformer("BAAI/bge-m3")
    doc_emb = torch.tensor(model.encode(DOCUMENTS, normalize_embeddings=True))
    qry_emb = torch.tensor(model.encode(QUERIES, normalize_embeddings=True))
    dim = doc_emb.shape[1]
    print(f"  dim={dim}, docs={len(DOCUMENTS)}, queries={len(QUERIES)}")

    # 2. 初始化
    print("\n[2/5] 初始化压缩器...")
    c = QJLCompressor(dim=dim)
    comp_1bit = c.compress(doc_emb)

    # 3. 无偏性
    print("\n[3/5] 无偏性验证...")
    results["unbiased"] = test_unbiasedness(c)
    print(f"  {'✅ 通过' if results['unbiased'] else '❌ 未通过'}")

    # 4. Recall + hybrid tradeoff
    print("\n[4/5] Recall@5 与 hybrid tradeoff...")
    K = 5
    results["recall_1bit"], r1_list = evaluate_recall(
        doc_emb,
        qry_emb,
        lambda q: c.inner_product(q, comp_1bit),
        k=K,
    )
    for q_text, r1 in zip(QUERIES, r1_list):
        print(f"  {q_text[:18]}  1bit={r1:.0%}")
    print(f"\n  平均 Recall@{K}: 1-bit={results['recall_1bit']:.0%}")

    outlier_counts = sorted({max(1, dim // 16), max(1, dim // 8), max(1, dim // 4)})
    hybrid_sweep = []
    for mode in ("global", "per_vector"):
        for n_outliers in outlier_counts:
            compressed = c.compress_3bit(doc_emb, n_outliers=n_outliers, outlier_mode=mode)
            recall, per_query = evaluate_recall(
                doc_emb,
                qry_emb,
                lambda q, comp=compressed: c.inner_product_3bit(q, comp),
                k=K,
            )
            row = {
                "mode": mode,
                "n_outliers": int(n_outliers),
                "bits_per_dim": c.hybrid_bits_per_dim(compressed),
                "recall": recall,
                "per_query": per_query,
            }
            hybrid_sweep.append(row)
            print(
                f"  hybrid[{mode:<10}] outliers={n_outliers:<3d}  "
                f"bits/dim≈{row['bits_per_dim']:.2f}  recall={recall:.0%}"
            )

    results["hybrid_sweep"] = hybrid_sweep
    results["hybrid_global_budget"] = next(
        row for row in hybrid_sweep if row["mode"] == "global" and row["n_outliers"] == dim // 16
    )
    results["hybrid_best_global"] = max(
        (row for row in hybrid_sweep if row["mode"] == "global"),
        key=lambda row: row["recall"],
    )
    results["hybrid_best_per_vector"] = max(
        (row for row in hybrid_sweep if row["mode"] == "per_vector"),
        key=lambda row: row["recall"],
    )

    # 5. 内存 + pack 校验 + reference 速度
    print("\n[5/5] 内存、pack 校验和 reference 扫描速度...")
    orig_kb = doc_emb.element_size() * doc_emb.nelement() / 1024
    packed = c.pack_bits(comp_1bit)
    packed_kb = packed.element_size() * packed.nelement() / 1024
    unpacked = c.unpack_bits(packed)
    results["pack_roundtrip"] = bool(torch.equal(unpacked, comp_1bit))
    results["memory_ratio"] = orig_kb / packed_kb
    print(f"  pack roundtrip: {'✅' if results['pack_roundtrip'] else '❌'}")
    print(f"  原始: {orig_kb:.1f} KB → packed: {packed_kb:.1f} KB（{orig_kb/packed_kb:.0f}x）")

    speed = benchmark_reference_scan(c, doc_emb, qry_emb[0])
    results["reference_speed"] = speed
    print(
        f"  dense scan: {speed['dense_scan_ms']:.3f}ms  "
        f"qjl scan: {speed['qjl_scan_ms']:.3f}ms  "
        f"query rotate: {speed['query_rotate_ms']:.3f}ms"
    )
    print(
        f"  scan speedup（仅扫描，不含 bitwise/MLX 优化）: {speed['scan_speedup']:.2f}x"
    )

    # 保存
    Path("results").mkdir(exist_ok=True)
    with open("results/phase1_qjl.json", "w") as f:
        json.dump(to_serializable(results), f, indent=2)

    # 总结
    print("\n" + "=" * 60)
    baseline_passed = (
        results["unbiased"]
        and results["recall_1bit"] >= 0.8
        and results["memory_ratio"] >= 20
        and results["pack_roundtrip"]
    )
    hybrid_gap = results["hybrid_global_budget"]["recall"] < 0.85
    print(f"  无偏性:   {'✅' if results['unbiased'] else '❌'}")
    print(f"  1-bit R@{K}: {results['recall_1bit']:.0%} {'✅' if results['recall_1bit']>=0.8 else '⚠️'}")
    print(
        f"  global hybrid（≈{results['hybrid_global_budget']['bits_per_dim']:.2f} bits/dim）"
        f" R@{K}: {results['hybrid_global_budget']['recall']:.0%} "
        f"{'✅' if results['hybrid_global_budget']['recall']>=0.85 else '⚠️'}"
    )
    print(
        f"  best per-vector diagnostic: R@{K}={results['hybrid_best_per_vector']['recall']:.0%} "
        f"at {results['hybrid_best_per_vector']['bits_per_dim']:.2f} bits/dim"
    )
    print(f"  内存压缩: {results['memory_ratio']:.0f}x {'✅' if results['memory_ratio']>=20 else '⚠️'}")
    print(
        f"\n  {'✅ Phase 1 基线通过：可以进入 PolarQuant；当前主要问题是 global hybrid 预算下的 recall。' if baseline_passed and hybrid_gap else ''}"
        f"{'✅ Phase 1 完整通过！下一步：实现 PolarQuant（arXiv:2502.02617）' if baseline_passed and not hybrid_gap else ''}"
        f"{'⚠️ Phase 1 基线仍需检查。' if not baseline_passed else ''}"
    )


if __name__ == "__main__":
    run()
