"""
ingest.py

Loads documents from data/corpus.json (each item having "id" and "text"), splits them
into overlapping word chunks, builds both a sparse BM25 index and a dense FAISS vector
index (all-MiniLM-L6-v2), and saves everything locally under index/.
"""

import json
import os
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CORPUS_PATH = "data/corpus.json"
INDEX_DIR = "index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 120   # words per chunk
CHUNK_OVERLAP = 30 # overlapping words between consecutive chunks


def tokenize_text(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used consistently for BM25 indexing and querying."""
    return re.findall(r"\w+", text.lower())


def load_documents(corpus_path: str = CORPUS_PATH) -> list[dict]:
    """Read documents from a JSON list where each item has 'id' and 'text'."""
    with open(corpus_path, "r", encoding="utf-8") as f:
        raw_docs = json.load(f)

    documents = []
    for item in raw_docs:
        doc_id = str(item["id"]).strip()
        text = str(item["text"]).strip()
        if doc_id and text:
            documents.append({"doc_id": doc_id, "text": text})
    return documents


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split a document into overlapping word-level chunks."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def build_chunks(documents: list[dict]) -> list[dict]:
    """Turn raw documents into flat chunk dictionaries with metadata."""
    all_chunks = []
    chunk_id = 0
    for doc in documents:
        pieces = chunk_text(doc["text"])
        for idx, piece in enumerate(pieces):
            all_chunks.append({
                "chunk_id": chunk_id,
                "doc_id": doc["doc_id"],
                "chunk_index": idx,
                "text": piece,
            })
            chunk_id += 1
    return all_chunks


def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    """Build an Okapi BM25 sparse lexical index over tokenized chunk texts."""
    tokenized_corpus = [tokenize_text(c["text"]) for c in chunks]
    return BM25Okapi(tokenized_corpus)


def build_dense_index(chunks: list[dict], model_name: str = EMBEDDING_MODEL) -> faiss.IndexFlatIP:
    """
    Encode chunks with a SentenceTransformer and store L2-normalized vectors in FAISS.
    Using IndexFlatIP on normalized vectors computes exact cosine similarity.
    """
    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_indexes(
    chunks: list[dict],
    bm25: BM25Okapi,
    faiss_index: faiss.IndexFlatIP,
    num_docs: int,
    index_dir: str = INDEX_DIR,
) -> None:
    """Persist chunks metadata, BM25 pickle, FAISS index, and config to disk."""
    os.makedirs(index_dir, exist_ok=True)

    with open(os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    with open(os.path.join(index_dir, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)

    faiss.write_index(faiss_index, os.path.join(index_dir, "faiss.index"))

    config = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "num_documents": num_docs,
        "num_chunks": len(chunks),
    }
    with open(os.path.join(index_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def main() -> None:
    print(f"Loading documents from '{CORPUS_PATH}'...")
    documents = load_documents(CORPUS_PATH)
    if not documents:
        raise RuntimeError(f"No valid documents found in '{CORPUS_PATH}'.")

    chunks = build_chunks(documents)
    print(f"Loaded {len(documents)} documents -> split into {len(chunks)} chunks.")

    print("Building BM25 sparse index...")
    bm25 = build_bm25_index(chunks)

    print(f"Building FAISS dense index using '{EMBEDDING_MODEL}'...")
    faiss_index = build_dense_index(chunks, EMBEDDING_MODEL)

    save_indexes(chunks, bm25, faiss_index, num_docs=len(documents), index_dir=INDEX_DIR)
    print(f"Saved indexes successfully to '{INDEX_DIR}/'.")


if __name__ == "__main__":
    main()
