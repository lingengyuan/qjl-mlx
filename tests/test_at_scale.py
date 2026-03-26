"""
Medium-scale validation (1000 documents, 50 queries)

Uses random unit vectors (dim=1024, seeded) for reproducibility.
No external dataset dependency.

Metrics:
  - Recall@1, Recall@5, Recall@10
  - Inner product Pearson correlation (score ordering fidelity)
  - Inner product bias (unbiasedness measure)
  - Memory compression ratio

Mode coverage:
  - QJL 1-bit
  - PolarQuant 2-bit (analytic)
  - PolarQuant 3-bit (analytic)
  - TurboQuant mse 3-bit (recommended)
  - TurboQuant prod 3-bit (theoretical)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from qjl_torch import QJLCompressor
from polar_quant import PolarQuantCompressor
from turbo_quant import TurboQuantCompressor, TurboCompressedMSE


N_DOCS = 1000
N_QUERIES = 50
DIM = 1024
SEED = 42


def generate_data(n_docs, n_queries, dim, seed):
    """Generate random unit vectors for reproducible evaluation."""
    rng = np.random.default_rng(seed)
    docs = rng.standard_normal((n_docs, dim)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = rng.standard_normal((n_queries, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return torch.tensor(docs), torch.tensor(queries)


def recall_at_k(true_scores, approx_scores, k):
    """Compute mean Recall@k across all queries."""
    n_queries = true_scores.shape[0]
    recalls = []
    for i in range(n_queries):
        true_topk = set(torch.topk(true_scores[i], k).indices.tolist())
        approx_topk = set(torch.topk(approx_scores[i], k).indices.tolist())
        recalls.append(len(true_topk & approx_topk) / k)
    return float(np.mean(recalls))


def score_correlation(true_scores, approx_scores):
    """Pearson correlation between true and approximate score vectors."""
    correlations = []
    for i in range(true_scores.shape[0]):
        t = true_scores[i].numpy()
        a = approx_scores[i].numpy()
        if np.std(t) < 1e-10 or np.std(a) < 1e-10:
            correlations.append(1.0)
        else:
            correlations.append(float(np.corrcoef(t, a)[0, 1]))
    return float(np.mean(correlations))


def score_bias(true_scores, approx_scores):
    """Mean bias: mean(approx - true) across all query-doc pairs."""
    diff = (approx_scores - true_scores).numpy()
    return float(np.mean(diff))


def evaluate_method(name, doc_emb, qry_emb, score_fn, true_scores):
    """Evaluate a compression method across all queries."""
    all_scores = []
    for i in range(qry_emb.shape[0]):
        scores = score_fn(qry_emb[i])
        all_scores.append(scores)
    approx_scores = torch.stack(all_scores)

    result = {
        "name": name,
        "recall_at_1": recall_at_k(true_scores, approx_scores, 1),
        "recall_at_5": recall_at_k(true_scores, approx_scores, 5),
        "recall_at_10": recall_at_k(true_scores, approx_scores, 10),
        "pearson_correlation": score_correlation(true_scores, approx_scores),
        "bias": score_bias(true_scores, approx_scores),
    }
    return result


def run():
    print("=" * 60)
    print(f"Medium-scale validation ({N_DOCS} docs, {N_QUERIES} queries, dim={DIM})")
    print("=" * 60)

    doc_emb, qry_emb = generate_data(N_DOCS, N_QUERIES, DIM, SEED)

    # True scores (float32 dense inner product)
    true_scores = qry_emb @ doc_emb.T

    results = {"n_docs": N_DOCS, "n_queries": N_QUERIES, "dim": DIM, "methods": []}

    # --- QJL 1-bit ---
    print("\n[1/5] QJL 1-bit ...")
    qjl = QJLCompressor(dim=DIM)
    qjl_comp = qjl.compress(doc_emb)
    r = evaluate_method("QJL 1-bit", doc_emb, qry_emb,
                        lambda q: qjl.inner_product(q, qjl_comp), true_scores)
    r["bits_per_dim"] = 1.0
    results["methods"].append(r)
    print(f"  R@1={r['recall_at_1']:.2%}  R@5={r['recall_at_5']:.2%}  R@10={r['recall_at_10']:.2%}  corr={r['pearson_correlation']:.4f}  bias={r['bias']:.6f}")

    # --- PolarQuant 2-bit analytic ---
    print("\n[2/5] PolarQuant 2-bit analytic ...")
    polar2 = PolarQuantCompressor(dim=DIM, angle_bits=2, codebook="analytic")
    polar2_comp = polar2.compress(doc_emb)
    r = evaluate_method("PolarQuant 2-bit", doc_emb, qry_emb,
                        lambda q: polar2.inner_product(q, polar2_comp), true_scores)
    r["bits_per_dim"] = polar2.theoretical_bits_per_dim()
    results["methods"].append(r)
    print(f"  R@1={r['recall_at_1']:.2%}  R@5={r['recall_at_5']:.2%}  R@10={r['recall_at_10']:.2%}  corr={r['pearson_correlation']:.4f}  bias={r['bias']:.6f}")

    # --- PolarQuant 3-bit analytic ---
    print("\n[3/5] PolarQuant 3-bit analytic ...")
    polar3 = PolarQuantCompressor(dim=DIM, angle_bits=3, codebook="analytic")
    polar3_comp = polar3.compress(doc_emb)
    r = evaluate_method("PolarQuant 3-bit", doc_emb, qry_emb,
                        lambda q: polar3.inner_product(q, polar3_comp), true_scores)
    r["bits_per_dim"] = polar3.theoretical_bits_per_dim()
    results["methods"].append(r)
    print(f"  R@1={r['recall_at_1']:.2%}  R@5={r['recall_at_5']:.2%}  R@10={r['recall_at_10']:.2%}  corr={r['pearson_correlation']:.4f}  bias={r['bias']:.6f}")

    # --- TurboQuant mse 3-bit ---
    print("\n[4/5] TURBOQUANTmse 3-bit (recommended) ...")
    turbo_mse = TurboQuantCompressor(dim=DIM, total_bits=3, mode="mse", polar_codebook="analytic")
    turbo_mse_comp = turbo_mse.compress(doc_emb)
    r = evaluate_method("TURBOQUANTmse 3-bit", doc_emb, qry_emb,
                        lambda q: turbo_mse.inner_product(q, turbo_mse_comp), true_scores)
    r["bits_per_dim"] = turbo_mse.theoretical_bits_per_dim()
    results["methods"].append(r)
    print(f"  R@1={r['recall_at_1']:.2%}  R@5={r['recall_at_5']:.2%}  R@10={r['recall_at_10']:.2%}  corr={r['pearson_correlation']:.4f}  bias={r['bias']:.6f}")

    # --- TurboQuant prod 3-bit ---
    print("\n[5/5] TURBOQUANTprod 3-bit (theoretical) ...")
    turbo_prod = TurboQuantCompressor(dim=DIM, total_bits=3, mode="prod", polar_codebook="analytic")
    turbo_prod_comp = turbo_prod.compress(doc_emb)
    r = evaluate_method("TURBOQUANTprod 3-bit", doc_emb, qry_emb,
                        lambda q: turbo_prod.inner_product(q, turbo_prod_comp), true_scores)
    r["bits_per_dim"] = turbo_prod.theoretical_bits_per_dim()
    results["methods"].append(r)
    print(f"  R@1={r['recall_at_1']:.2%}  R@5={r['recall_at_5']:.2%}  R@10={r['recall_at_10']:.2%}  corr={r['pearson_correlation']:.4f}  bias={r['bias']:.6f}")

    # --- Summary ---
    mse_result = next(m for m in results["methods"] if m["name"] == "TURBOQUANTmse 3-bit")
    prod_result = next(m for m in results["methods"] if m["name"] == "TURBOQUANTprod 3-bit")
    polar2_result = next(m for m in results["methods"] if m["name"] == "PolarQuant 2-bit")

    results["passed"] = bool(
        mse_result["recall_at_5"] >= polar2_result["recall_at_5"]
        and abs(prod_result["bias"]) < 0.05
    )

    Path("results").mkdir(exist_ok=True)
    with open("results/at_scale_validation.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("Summary:")
    for m in results["methods"]:
        print(f"  {m['name']:<25}  R@5={m['recall_at_5']:.2%}  bits/dim={m['bits_per_dim']:.2f}  corr={m['pearson_correlation']:.4f}")
    print(f"\n  mse R@5 >= PolarQuant 2-bit R@5: {'✅' if mse_result['recall_at_5'] >= polar2_result['recall_at_5'] else '⚠️'}")
    print(f"  prod bias < 0.05: {'✅' if abs(prod_result['bias']) < 0.05 else '⚠️'} (bias={prod_result['bias']:.6f})")
    print(f"\n  {'✅ At-scale validation passed.' if results['passed'] else '⚠️ At-scale validation needs review.'}")


if __name__ == "__main__":
    run()
