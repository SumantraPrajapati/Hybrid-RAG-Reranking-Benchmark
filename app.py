"""
app.py

Simple interactive CLI for querying the RAG pipeline.
Lets the user pick a retrieval mode, inspects the top-3 retrieved chunks with scores,
and generates an answer via an OpenAI-compatible API, local Ollama, or local HuggingFace model.
"""

import os

import requests

from retriever import load_indexes, search

MODE_MENU = {
    "1": "dense",
    "2": "hybrid",
    "3": "hybrid_rerank",
}


def build_rag_prompt(question: str, chunks: list[dict]) -> str:
    """Format retrieved chunks into a grounded RAG prompt."""
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(f"[{i}] (Source: {c['doc_id']})\n{c['text']}")
    context = "\n\n".join(context_blocks)

    return (
        "Answer the user's question concisely using ONLY the provided context. "
        "Cite the source document name(s) in brackets.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def call_openai_compatible(prompt: str) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def call_ollama(prompt: str) -> str:
    """Call a local Ollama server at http://localhost:11434."""
    base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "llama3.2")

    response = requests.post(
        f"{base_url}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def call_huggingface_local(prompt: str) -> str:
    """Run a small local HuggingFace text-generation pipeline if configured."""
    from transformers import pipeline

    model_name = os.getenv("HF_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    generator = pipeline("text-generation", model=model_name, max_new_tokens=200)
    output = generator(prompt, do_sample=False)[0]["generated_text"]
    return output[len(prompt):].strip()


def generate_answer(question: str, chunks: list[dict]) -> str:
    """
    Generate an answer using the configured LLM backend:
      1. OpenAI-compatible API if OPENAI_API_KEY is set
      2. Local HuggingFace model if LLM_PROVIDER=huggingface
      3. Local Ollama if reachable on localhost:11434 (or LLM_PROVIDER=ollama)
      4. Graceful fallback displaying top retrieved context if no LLM is active
    """
    prompt = build_rag_prompt(question, chunks)
    provider = os.getenv("LLM_PROVIDER", "").lower()

    if provider == "openai" or (not provider and os.getenv("OPENAI_API_KEY")):
        return call_openai_compatible(prompt)

    if provider == "huggingface":
        return call_huggingface_local(prompt)

    if provider == "ollama" or not provider:
        try:
            return call_ollama(prompt)
        except requests.RequestException:
            if provider == "ollama":
                raise

    return (
        "[No LLM backend detected]\n"
        "Set OPENAI_API_KEY (or start Ollama locally / set LLM_PROVIDER=huggingface) "
        "to generate natural-language answers.\n"
        f"Most relevant excerpt ({chunks[0]['doc_id']}):\n{chunks[0]['text']}"
    )


def print_retrieved_chunks(chunks: list[dict]) -> None:
    """Display top-3 retrieved chunks and scores cleanly."""
    print("\nTop-3 Retrieved Chunks:")
    print("-" * 60)
    for rank, chunk in enumerate(chunks, start=1):
        preview = chunk["text"][:220].replace("\n", " ")
        if len(chunk["text"]) > 220:
            preview += "..."
        print(
            f"#{rank} | doc={chunk['doc_id']} (chunk {chunk['chunk_index']}) "
            f"| score={chunk['score']:.4f}"
        )
        print(f"    {preview}\n")


def main() -> None:
    print("Loading RAG indexes and models...")
    state = load_indexes()
    print("Ready! Type 'quit' or 'exit' to stop.\n")

    while True:
        question = input("Question: ").strip()
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        print("Select retrieval mode: [1] dense  [2] hybrid  [3] hybrid_rerank (default: 3)")
        choice = input("Mode (1/2/3): ").strip() or "3"
        mode = MODE_MENU.get(choice)
        if not mode:
            print("Invalid choice; defaulting to hybrid_rerank.")
            mode = "hybrid_rerank"

        chunks = search(question, mode=mode, state=state, top_k=3)
        print_retrieved_chunks(chunks)

        try:
            answer = generate_answer(question, chunks)
        except Exception as exc:
            answer = f"[LLM error: {exc}]"

        print("Answer:")
        print("-" * 60)
        print(answer)
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
