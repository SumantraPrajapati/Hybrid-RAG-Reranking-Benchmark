"""
retriever.py

Implements three retrieval modes over the saved chunks, BM25, and FAISS indexes:
  1. dense         - Vector similarity search with all-MiniLM-L6-v2 + FAISS
  2. hybrid        - BM25 + FAISS fused via Reciprocal Rank Fusion (RRF)
  3. hybrid_rerank - Hybrid RRF candidates reranked with cross-encoder/ms-marco-MiniLM-L-6-v2
"""

import json
import os
import pickle

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from ingest import tokenize_text

INDEX_DIR = "index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVAL_MODES = ("dense", "hybrid", "hybrid_rerank")


def load_indexes(index_dir: str = INDEX_DIR) -> dict:
    """Load saved chunks, BM25 index, FAISS index, and both neural models into a dict."""
    if not os.path.exists(os.path.join(index_dir, "chunks.json")):
        raise FileNotFoundError(
            f"Index not found in '{index_dir}/'. Run 'python ingest.py' first."
        )

    with open(os.path.join(index_dir, "chunks.json"), "r", encoding="utf-8") as f:
        chunks = json.load(f)

    with open(os.path.join(index_dir, "bm25.pkl"), "rb") as f:
        bm25 = pickle.load(f)

    faiss_index = faiss.read_index(os.path.join(index_dir, "faiss.index"))
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

    return {
        "chunks": chunks,
        "bm25": bm25,
        "faiss_index": faiss_index,
        "embed_model": embed_model,
        "cross_encoder": cross_encoder,
    }


def _dense_candidates(query: str, state: dict, top_k: int) -> list[tuple[int, float]]:
    """Return top_k (chunk_id, cosine_similarity) pairs from FAISS."""
    query_vec = state["embed_model"].encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vec = np.asarray(query_vec, dtype="float32")
    k = min(top_k, len(state["chunks"]))
    scores, indices = state["faiss_index"].search(query_vec, k)
    return [
        (int(idx), float(score))
        for idx, score in zip(indices[0], scores[0])
        if idx >= 0
    ]


def _bm25_candidates(query: str, state: dict, top_k: int) -> list[tuple[int, float]]:
    """Return top_k (chunk_id, bm25_score) pairs from BM25Okapi."""
    tokens = tokenize_text(query)
    scores = state["bm25"].get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][: min(top_k, len(scores))]
    return [(int(idx), float(scores[idx])) for idx in top_indices]


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """
    Combine multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Math behind RRF:
        For each candidate chunk d and each retriever list L_i, let rank_i(d)
        be the 1-indexed position of d in L_i (1 = best). The fused score is:

            RRF(d) = sum_{i} 1 / (rrf_k + rank_i(d))

        Why it works:
        - It is rank-based, so incompatible raw scales (e.g., cosine similarity
          in [-1, 1] vs unbounded BM25 scores) do not need manual normalization.
        - The smoothing constant rrf_k (standard default = 60) reduces the
          disproportionate impact of outlier #1 ranks while rewarding chunks
          that rank consistently well across both dense and sparse retrievers.
    """
    fused_scores: dict[int, float] = {}

    for ranked_list in ranked_lists:
        for rank_zero_based, (chunk_id, _raw_score) in enumerate(ranked_list):
            rank = rank_zero_based + 1  # convert 0-based index to 1-based rank
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    # Sort descending by combined RRF score
    return sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)


def _format_results(
    scored_ids: list[tuple[int, float]],
    chunks: list[dict],
    mode: str,
) -> list[dict]:
    """Attach chunk metadata to (chunk_id, score) pairs."""
    results = []
    for chunk_id, score in scored_ids:
        chunk = chunks[chunk_id]
        results.append({
            "chunk_id": chunk_id,
            "doc_id": chunk["doc_id"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "score": score,
            "mode": mode,
        })
    return results


def retrieve_dense(query: str, state: dict, top_k: int = 3) -> list[dict]:
    """Mode 1: Pure dense vector search via SentenceTransformer + FAISS."""
    candidates = _dense_candidates(query, state, top_k=top_k)
    return _format_results(candidates, state["chunks"], mode="dense")


def retrieve_hybrid(
    query: str,
    state: dict,
    top_k: int = 3,
    candidate_k: int = 15,
    rrf_k: int = 60,
) -> list[dict]:
    """Mode 2: Hybrid retrieval combining FAISS + BM25 via Reciprocal Rank Fusion."""
    dense_list = _dense_candidates(query, state, top_k=candidate_k)
    bm25_list = _bm25_candidates(query, state, top_k=candidate_k)

    fused = reciprocal_rank_fusion([dense_list, bm25_list], rrf_k=rrf_k)
    return _format_results(fused[:top_k], state["chunks"], mode="hybrid")


def retrieve_hybrid_rerank(
    query: str,
    state: dict,
    top_k: int = 3,
    candidate_k: int = 15,
    rrf_k: int = 60,
) -> list[dict]:
    """
    Mode 3: Stage-1 Hybrid RRF retrieval followed by Stage-2 Cross-Encoder reranking.
    The Cross-Encoder jointly encodes (query, chunk_text) with full self-attention,
    yielding higher precision than bi-encoder dot products.
    """
    stage1_candidates = retrieve_hybrid(
        query,
        state,
        top_k=candidate_k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
    )
    if not stage1_candidates:
        return []

    pairs = [(query, c["text"]) for c in stage1_candidates]
    rerank_scores = state["cross_encoder"].predict(pairs, show_progress_bar=False)

    reranked = []
    for candidate, score in zip(stage1_candidates, rerank_scores):
        item = dict(candidate)
        item["score"] = float(score)
        item["mode"] = "hybrid_rerank"
        reranked.append(item)

    reranked.sort(key=lambda item: item["score"], reverse=True)
    return reranked[:top_k]


def search(query: str, mode: str, state: dict, top_k: int = 3) -> list[dict]:
    """Dispatch query to one of: 'dense', 'hybrid', 'hybrid_rerank'."""
    if mode == "dense":
        return retrieve_dense(query, state, top_k=top_k)
    if mode == "hybrid":
        return retrieve_hybrid(query, state, top_k=top_k)
    if mode == "hybrid_rerank":
        return retrieve_hybrid_rerank(query, state, top_k=top_k)
    raise ValueError(f"Unknown retrieval mode '{mode}'. Choose from {RETRIEVAL_MODES}.")
