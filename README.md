# Hybrid RAG & Cross-Encoder Reranking Benchmark

I built this small project to see where plain vector search breaks on technical docs and how much **BM25 + Reciprocal Rank Fusion (RRF)** and **Cross-Encoder reranking** actually help (and what they cost in latency).

Instead of wrapping everything in LangChain or LlamaIndex, the whole pipeline is four plain Python files using `faiss-cpu`, `rank_bm25`, and `sentence-transformers`.

---

## Why bother testing this?

Embeddings like `all-MiniLM-L6-v2` are great when a question uses different words than the document, but they tend to blur things together on:
- **Exact identifiers & error codes** (e.g., `ERR-7094X` vs `ERR-7094Y`, `v2.14.8-rc3` vs `v2.14.9-hotfix2`)
- **Closely related concepts** (e.g., `DPO` vs `GRPO`, `Raft` vs `Multi-Paxos`, `AdamW` vs `Sophia`)

So I put together a 24-document corpus (`data/corpus.json`) and 18 test queries (`data/queries.json`) split into three buckets (`exact_code_lookup`, `hard_negative_semantic`, `paraphrase_conceptual`) to compare three retrieval setups side-by-side.

---

## How the pipeline works

### 1. Indexing (`ingest.py`)

```mermaid
flowchart LR
    A["data/corpus.json (24 docs)"] --> B["Word Chunker (120 words, 30 overlap)"]
    B --> C["chunks.json"]
    B --> D["Tokenizer (lowercase alphanumeric)"]
    D --> E["BM25Okapi -> index/bm25.pkl"]
    B --> F["all-MiniLM-L6-v2 (normalized embeddings)"]
    F --> G["FAISS IndexFlatIP -> index/faiss.index"]
```

### 2. Retrieval Modes (`retriever.py`)

```mermaid
flowchart TD
    Q["User Query"] --> M1["Mode 1: dense"]
    Q --> M2["Mode 2: hybrid"]
    Q --> M3["Mode 3: hybrid_rerank"]

    M1 --> D1["FAISS Cosine Search (top 3)"]

    M2 --> D2["FAISS (top 15)"]
    M2 --> B2["BM25 (top 15)"]
    D2 --> RRF["Reciprocal Rank Fusion (k=60)"]
    B2 --> RRF
    RRF --> OUT2["Top 3 Chunks"]

    M3 --> RRF3["Stage 1: Hybrid RRF (top 15 candidates)"]
    RRF3 --> CE["Stage 2: Cross-Encoder (ms-marco-MiniLM-L-6-v2)"]
    CE --> OUT3["Reranked Top 3 Chunks"]
```

---

## Benchmark Results

Running `python evaluate.py` on the 24-doc / 18-query dataset (`k = 3`, CPU):

| Mode | Recall@3 | MRR@3 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| `dense` | 1.0000 | 0.9444 | 15.23 |
| `hybrid` | 1.0000 | 1.0000 | 11.64 |
| `hybrid_rerank` | 1.0000 | 1.0000 | 218.77 |

### Per-Category MRR@3 Breakdown

| Query Category | `dense` | `hybrid` | `hybrid_rerank` |
| :--- | :---: | :---: | :---: |
| `exact_code_lookup` (n=5) | 0.9000 | 1.0000 | 1.0000 |
| `hard_negative_semantic` (n=10) | 0.9500 | 1.0000 | 1.0000 |
| `paraphrase_conceptual` (n=3) | 1.0000 | 1.0000 | 1.0000 |

**Takeaways from this run:**
- `dense` already found the right doc somewhere in the top 3 (`Recall@3 = 1.0`), so on a small 24-doc corpus the gap shows up in **ranking order (`MRR@3`)** rather than recall.
- Adding BM25 via RRF (`hybrid`) bumped `exact_code_lookup` from `0.90` to `1.00` and `hard_negative_semantic` from `0.95` to `1.00`, with basically zero latency penalty (~12–16 ms).
- `hybrid_rerank` costs ~219 ms on CPU because the Cross-Encoder runs full self-attention over all 15 `(query, chunk)` pairs. On a small corpus `hybrid` already hits `1.0` MRR@3, whereas on larger/noisier corpora with hundreds of overlapping chunks the Cross-Encoder becomes much more worth the latency hit.

---

## Quick Math Notes

- **Reciprocal Rank Fusion (RRF)**: Instead of trying to normalize cosine similarities (`[-1, 1]`) and BM25 scores (unbounded), RRF only uses each chunk's 1-based rank:


```math
\mathrm{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \mathrm{rank}_r(d)}, \qquad \mathcal{R} = \{\text{dense},\ \text{BM25}\}
```

| Symbol | Matlab |
|---|---|
| $d$ | Document ya chunk |
| $\mathcal{R}$ | Retrievers ka set (dense aur BM25) |
| $\mathrm{rank}_r(d)$ | Retriever $r$ ki list mein $d$ ki position (1 se shuru) |
| $k$ | Smoothing constant (aam taur par 60) |
  With $k = 60$, a chunk that shows up near the top of *both* lists beats a chunk that only spiked in one.

- **MRR@3 (Mean Reciprocal Rank)**: Looks at the rank $r_q \in \{1, 2, 3\}$ of the *first* relevant doc in the top 3 ($1/r_q$, or $0$ if missed) and averages across all $Q$ queries:

  $$\text{MRR@3} = \frac{1}{Q} \sum_{q=1}^{Q} \frac{1}{r_q}$$

---

## Repo Layout

```text
hybrid-rag-benchmark/
├── data/
│   ├── corpus.json       # 24 technical notes ("id", "text")
│   └── queries.json      # 18 labeled queries ("query", "relevant_ids", "category")
├── ingest.py             # Chunks corpus.json and builds BM25 + FAISS indexes
├── retriever.py          # Implements dense, hybrid (RRF), and hybrid_rerank
├── evaluate.py           # Runs benchmark and writes benchmark_results.csv
├── app.py                # Interactive CLI with OpenAI / Ollama / local HF LLM support
├── requirements.txt
└── .gitignore
```

---

## Running It Yourself

### 1. Setup

```bash
git clone <your-repo-url>
cd hybrid-rag-benchmark

python3 -m venv .venv
source .venv/bin/activate

# Tip: on CPU-only Linux, installing CPU torch first avoids downloading ~2.5 GB of CUDA wheels
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

### 2. Build the local indexes

```bash
python ingest.py
```

This creates `index/` (`chunks.json`, `bm25.pkl`, `faiss.index`, `config.json`).

### 3. Run the benchmark

```bash
python evaluate.py
```

Prints both tables in the terminal and saves the summary numbers to `benchmark_results.csv`.

### 4. Try the interactive CLI (`app.py`)

```bash
python app.py
```

Type any question, pick `1` (`dense`), `2` (`hybrid`), or `3` (`hybrid_rerank`), and see the top-3 chunks with scores. If you want an LLM-generated answer on top of the retrieved chunks, configure any of these:

```bash
# Option A: OpenAI-compatible API (OpenAI, Groq, Together, LM Studio, etc.)
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"  # optional
export LLM_MODEL="gpt-4o-mini"                    # optional
python app.py

# Option B: Local Ollama (auto-detected if running on localhost:11434)
export LLM_PROVIDER="ollama"
export OLLAMA_MODEL="llama3.2"
python app.py

# Option C: Local HuggingFace pipeline
export LLM_PROVIDER="huggingface"
export HF_LLM_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
python app.py
```

If no LLM backend is running, `app.py` still prints the retrieved chunks and falls back cleanly without erroring out.
