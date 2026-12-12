"""
evaluate.py

Benchmarks all 3 retrieval modes (dense, hybrid, hybrid_rerank) on data/queries.json.
Computes Recall@3, MRR@3, and average query latency (ms), prints a clean summary
table in the terminal, and saves the results to benchmark_results.csv.
"""

import csv
import json
import time

from retriever import RETRIEVAL_MODES, load_indexes, search

QUERIES_PATH = "data/queries.json"
RESULTS_CSV = "benchmark_results.csv"
TOP_K = 3
CATEGORY_ORDER = [
    "exact_code_lookup",
    "hard_negative_semantic",
    "paraphrase_conceptual",
]


def compute_recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = TOP_K) -> float:
    """
    Recall@K = (# of unique relevant docs found in top K) / (total # of relevant docs).
    """
    if not relevant_doc_ids:
        return 0.0
    top_k_docs = set(retrieved_doc_ids[:k])
    relevant_set = set(relevant_doc_ids)
    hits = len(top_k_docs & relevant_set)
    return hits / len(relevant_set)


def compute_reciprocal_rank_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: list[str],
    k: int = TOP_K,
) -> float:
    """
    Reciprocal Rank@K for a single query (averaged across queries to give MRR@K).

    Math behind MRR (Mean Reciprocal Rank):
        For a query q, scan the top-K retrieved results from rank 1 to K and find
        the position r_q of the FIRST relevant document:

            RR_q = 1 / r_q   (if a relevant doc appears in top K)
            RR_q = 0       (if no relevant doc appears in top K)

        Averaging RR_q over all Q queries yields MRR@K:

            MRR@K = (1 / Q) * sum_{q=1}^{Q} RR_q

        Unlike Recall@K (which ignores ordering within the top K), MRR@K
        rewards placing the relevant document at rank 1 (1.0) over rank 2 (0.5)
        or rank 3 (0.333).
    """
    relevant_set = set(relevant_doc_ids)
    for idx, doc_id in enumerate(retrieved_doc_ids[:k]):
        if doc_id in relevant_set:
            return 1.0 / (idx + 1)
    return 0.0


def evaluate_mode(mode: str, queries: list[dict], state: dict, k: int = TOP_K) -> dict:
    """Run all benchmark queries for a single retrieval mode and aggregate metrics."""
    recalls = []
    reciprocal_ranks = []
    latencies_ms = []
    misses = []
    category_rrs: dict[str, list[float]] = {}

    for idx, q in enumerate(queries):
        qid = q.get("id", f"q{idx + 1:02d}")
        relevant_ids = q["relevant_ids"]
        category = q.get("category", "uncategorized")

        start = time.perf_counter()
        results = search(q["query"], mode=mode, state=state, top_k=k)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        retrieved_doc_ids = [r["doc_id"] for r in results]
        recall = compute_recall_at_k(retrieved_doc_ids, relevant_ids, k=k)
        rr = compute_reciprocal_rank_at_k(retrieved_doc_ids, relevant_ids, k=k)

        recalls.append(recall)
        reciprocal_ranks.append(rr)
        latencies_ms.append(elapsed_ms)
        category_rrs.setdefault(category, []).append(rr)

        if rr == 0.0:
            misses.append((qid, category, relevant_ids, retrieved_doc_ids))

    category_mrr = {
        cat: sum(scores) / len(scores) for cat, scores in category_rrs.items()
    }

    return {
        "mode": mode,
        "num_queries": len(queries),
        "recall_at_3": sum(recalls) / len(recalls),
        "mrr_at_3": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "avg_latency_ms": sum(latencies_ms) / len(latencies_ms),
        "category_mrr": category_mrr,
        "category_counts": {cat: len(scores) for cat, scores in category_rrs.items()},
        "misses": misses,
    }


def print_results_table(summary_rows: list[dict]) -> None:
    """Print overall comparison table and per-category MRR@3 breakdown to stdout."""
    header = f"{'Mode':<16} | {'Recall@3':>10} | {'MRR@3':>10} | {'Avg Latency (ms)':>18}"
    separator = "-" * len(header)

    print("\n" + separator)
    print("Hybrid RAG & Cross-Encoder Reranking Benchmark (k=3)")
    print(separator)
    print(header)
    print(separator)
    for row in summary_rows:
        print(
            f"{row['mode']:<16} | "
            f"{row['recall_at_3']:>10.4f} | "
            f"{row['mrr_at_3']:>10.4f} | "
            f"{row['avg_latency_ms']:>18.2f}"
        )
    print(separator)

    # Collect categories in preferred display order, followed by any extra categories
    seen_cats = list(summary_rows[0]["category_mrr"].keys())
    ordered_cats = [c for c in CATEGORY_ORDER if c in seen_cats]
    ordered_cats.extend(c for c in seen_cats if c not in ordered_cats)

    cat_header = f"{'Category':<28} | {'dense':>8} | {'hybrid':>8} | {'hybrid_rerank':>14}"
    cat_sep = "-" * len(cat_header)
    by_mode = {row["mode"]: row for row in summary_rows}
    counts = summary_rows[0]["category_counts"]

    print("\n" + cat_sep)
    print("Per-Category MRR@3 Breakdown")
    print(cat_sep)
    print(cat_header)
    print(cat_sep)
    for cat in ordered_cats:
        label = f"{cat} (n={counts[cat]})"
        print(
            f"{label:<28} | "
            f"{by_mode['dense']['category_mrr'][cat]:>8.4f} | "
            f"{by_mode['hybrid']['category_mrr'][cat]:>8.4f} | "
            f"{by_mode['hybrid_rerank']['category_mrr'][cat]:>14.4f}"
        )
    print(cat_sep + "\n")


def save_results_csv(summary_rows: list[dict], filepath: str = RESULTS_CSV) -> None:
    """Save aggregated benchmark metrics to CSV."""
    fieldnames = ["mode", "num_queries", "recall_at_3", "mrr_at_3", "avg_latency_ms"]
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({
                "mode": row["mode"],
                "num_queries": row["num_queries"],
                "recall_at_3": round(row["recall_at_3"], 4),
                "mrr_at_3": round(row["mrr_at_3"], 4),
                "avg_latency_ms": round(row["avg_latency_ms"], 2),
            })


def main() -> None:
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    print("Loading indexes and models...")
    state = load_indexes()

    # Warm up models once so first-query PyTorch initialization does not skew latency
    for mode in RETRIEVAL_MODES:
        _ = search(queries[0]["query"], mode=mode, state=state, top_k=TOP_K)

    summary_rows = []
    for mode in RETRIEVAL_MODES:
        metrics = evaluate_mode(mode, queries, state, k=TOP_K)
        summary_rows.append(metrics)

    print_results_table(summary_rows)

    # Print any missed queries per mode for quick error analysis
    for row in summary_rows:
        if row["misses"]:
            print(f"[{row['mode']}] Missed queries:")
            for qid, category, expected, got in row["misses"]:
                print(f"  - {qid} ({category}): expected {expected}, got {got}")
        else:
            print(f"[{row['mode']}] 0 misses (100% hit rate in top-{TOP_K}).")

    save_results_csv(summary_rows, RESULTS_CSV)
    print(f"\nSaved benchmark results to '{RESULTS_CSV}'.")


if __name__ == "__main__":
    main()
