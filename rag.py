"""
RAG module: chunking, embeddings via Ollama, ChromaDB vector store.
"""
import re
import uuid
from pathlib import Path

import chromadb
from chromadb.config import Settings


# Default chunk size and overlap (characters)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
COLLECTION_NAME = "ollama_playground_rag"
PERSIST_DIR = "./chroma_db"


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    by_paragraph: bool = True,
) -> list[str]:
    """
    Split text into chunks. Tries paragraph boundaries first (\n\n), then
    falls back to fixed-size chunks with overlap.
    """
    if not text or not text.strip():
        return []
    text = text.strip()
    if by_paragraph:
        parts = re.split(r"\n\s*\n", text)
        chunks = []
        current = []
        current_len = 0
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if current_len + len(p) + 2 <= chunk_size and current:
                current.append(p)
                current_len += len(p) + 2
            else:
                if current:
                    chunks.append("\n\n".join(current))
                current = [p] if p else []
                current_len = len(p)
        if current:
            chunks.append("\n\n".join(current))
        if chunks:
            return chunks
    # Fixed-size with overlap
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if not chunk.strip():
            start = end - overlap
            continue
        chunks.append(chunk)
        start = end - overlap
        if start >= len(text):
            break
    return chunks


def get_embeddings(model: str, texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of texts using Ollama. Returns list of vectors."""
    if not texts:
        return []
    import ollama
    try:
        response = ollama.embed(model=model, input=texts)
        return response.get("embeddings", [])
    except Exception:
        # Fallback: one-by-one for compatibility
        out = []
        for t in texts:
            r = ollama.embed(model=model, input=t)
            emb = r.get("embeddings", [[]])
            out.append(emb[0] if emb else [])
        return out


def get_chroma_client(persist_directory: str = PERSIST_DIR):
    """Return a persistent ChromaDB client."""
    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=persist_directory,
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection(client=None, collection_name: str = COLLECTION_NAME):
    """Get or create the RAG collection. Uses pre-computed embeddings (no embedding function)."""
    if client is None:
        client = get_chroma_client()
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def index_documents(
    texts: list[str],
    embed_model: str,
    persist_directory: str = PERSIST_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, str | None]:
    """
    Chunk texts, embed with Ollama, add to ChromaDB. Returns (num_chunks, error_message).
    """
    all_chunks = []
    for t in texts:
        if not t or not t.strip():
            continue
        all_chunks.extend(
            chunk_text(t, chunk_size=chunk_size, overlap=chunk_overlap)
        )
    if not all_chunks:
        return 0, None
    try:
        embeddings = get_embeddings(embed_model, all_chunks)
    except Exception as e:
        return 0, str(e)
    if len(embeddings) != len(all_chunks):
        return 0, "Embedding count mismatch"
    client = get_chroma_client(persist_directory)
    coll = get_collection(client, COLLECTION_NAME)
    ids = [str(uuid.uuid4()) for _ in all_chunks]
    coll.add(ids=ids, documents=all_chunks, embeddings=embeddings)
    return len(all_chunks), None


def query_rag(
    query: str,
    embed_model: str,
    top_k: int = 5,
    persist_directory: str = PERSIST_DIR,
) -> tuple[list[str], str | None]:
    """
    Embed query, retrieve top-k chunks from ChromaDB. Returns (list of document chunks, error).
    """
    import ollama
    try:
        response = ollama.embed(model=embed_model, input=query)
        query_emb = response.get("embeddings", [[]])
        if not query_emb:
            return [], "Empty embedding response"
        query_emb = query_emb[0] if isinstance(query_emb[0], list) else query_emb
    except Exception as e:
        return [], str(e)
    client = get_chroma_client(persist_directory)
    coll = get_collection(client, COLLECTION_NAME)
    n = coll.count()
    if n == 0:
        return [], None
    try:
        results = coll.query(
            query_embeddings=[query_emb],
            n_results=min(top_k, n),
            include=["documents"],
        )
    except Exception as e:
        return [], str(e)
    docs = results.get("documents", [[]])
    chunks = docs[0] if docs else []
    return chunks, None
