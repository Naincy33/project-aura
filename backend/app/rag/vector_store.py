import asyncio
from pathlib import Path
import math
import os
import re
import uuid
from collections import Counter
from functools import lru_cache

import chromadb
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY

BACKEND_DIR = Path(__file__).resolve().parents[2]
CHROMA_DIR = BACKEND_DIR / "data" / "chroma"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

db = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = db.get_or_create_collection(
    name="aura_documents",
    metadata={"hnsw:space": "cosine"},
)

client = genai.Client(api_key=GEMINI_API_KEY)
EMBEDDING_MODEL = "gemini-embedding-001"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
DEFAULT_CANDIDATE_K = 15


@lru_cache(maxsize=1)
def get_reranker():
    """Import and load the local Cross-Encoder only when reranking is enabled."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, device="cpu")


def rerank_candidates(question: str, candidates: list[dict]) -> list[dict]:
    """Score query/chunk pairs with a local Cross-Encoder and sort by relevance."""
    if not candidates:
        return []

    pairs = [(question, item["text"]) for item in candidates]
    scores = get_reranker().predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    reranked = []
    for item, score in zip(candidates, scores):
        record = dict(item)
        record["rerank_score"] = float(score)
        reranked.append(record)

    return sorted(
        reranked,
        key=lambda item: item["rerank_score"],
        reverse=True,
    )


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


async def create_embeddings(texts: list[str], task_type: str):
    response = await client.aio.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [item.values for item in response.embeddings]


async def index_document(pages: list[str], filename: str, document_id: str):
    page_chunks = []
    for page_number, page_text in enumerate(pages, start=1):
        for chunk_number, chunk in enumerate(chunk_text(page_text)):
            page_chunks.append({
                "text": chunk,
                "page": page_number,
                "page_chunk": chunk_number,
            })

    if not page_chunks:
        raise ValueError("No extractable text found in this PDF.")

    for start in range(0, len(page_chunks), 32):
        batch = page_chunks[start:start + 32]
        texts = [item["text"] for item in batch]
        vectors = await create_embeddings(texts, "RETRIEVAL_DOCUMENT")
        ids = [str(uuid.uuid4()) for _ in batch]
        metadatas = [
            {
                "source": filename,
                "document_id": document_id,
                "page": item["page"],
                "chunk": start + index,
            }
            for index, item in enumerate(batch)
        ]
        collection.add(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )

    return len(page_chunks)


def bm25_rank(query: str, documents: list[str]) -> list[tuple[int, float]]:
    """Dependency-free BM25 ranking over the selected PDF's chunks."""
    query_terms = tokenize(query)
    tokenized_docs = [tokenize(doc) for doc in documents]
    doc_count = len(tokenized_docs)

    if not query_terms or not doc_count:
        return []

    doc_lengths = [len(tokens) for tokens in tokenized_docs]
    avgdl = sum(doc_lengths) / max(doc_count, 1)
    frequencies = [Counter(tokens) for tokens in tokenized_docs]

    document_frequency = Counter()
    for term in set(query_terms):
        document_frequency[term] = sum(
            1 for freq in frequencies if freq.get(term, 0) > 0
        )

    scores = []
    for index, freq in enumerate(frequencies):
        score = 0.0
        dl = doc_lengths[index]
        for term in query_terms:
            tf = freq.get(term, 0)
            if not tf:
                continue
            df = document_frequency[term]
            idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
            denominator = tf + BM25_K1 * (
                1 - BM25_B + BM25_B * dl / max(avgdl, 1)
            )
            score += idf * (tf * (BM25_K1 + 1)) / denominator
        if score > 0:
            scores.append((index, score))

    return sorted(scores, key=lambda item: item[1], reverse=True)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    scores = {}
    for ranked_list in ranked_lists:
        for rank, item_id in enumerate(ranked_list, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


async def retrieve_chunks(
    question: str,
    document_id: str,
    top_k: int = 5,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    use_reranker: bool = True,
) -> list[dict]:
    """
    Two-stage retrieval:
    1. Gemini vector search + BM25 combined with Reciprocal Rank Fusion.
    2. Local Cross-Encoder reranks the candidate pool before returning top_k.
    """
    if not document_id:
        return []

    stored = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"],
    )
    all_ids = stored.get("ids") or []
    all_docs = stored.get("documents") or []
    all_meta = stored.get("metadatas") or []

    if not all_ids:
        return []

    candidate_count = min(max(candidate_k, top_k), len(all_ids))
    query_vectors = await create_embeddings([question], "RETRIEVAL_QUERY")

    semantic = collection.query(
        query_embeddings=query_vectors,
        n_results=min(candidate_count * 2, len(all_ids)),
        where={"document_id": document_id},
        include=["documents", "metadatas", "distances"],
    )

    semantic_ids = (semantic.get("ids") or [[]])[0]
    semantic_distances = (semantic.get("distances") or [[]])[0]
    semantic_distance_by_id = dict(zip(semantic_ids, semantic_distances))

    bm25_results = bm25_rank(question, all_docs)
    bm25_ids = [
        all_ids[index]
        for index, _ in bm25_results[:candidate_count * 2]
    ]

    fused = reciprocal_rank_fusion([semantic_ids, bm25_ids])
    id_to_record = {
        item_id: {
            "id": item_id,
            "text": text,
            "metadata": metadata or {},
            "semantic_distance": semantic_distance_by_id.get(item_id),
        }
        for item_id, text, metadata in zip(all_ids, all_docs, all_meta)
    }

    candidates = []
    for item_id, rrf_score in fused[:candidate_count]:
        record = id_to_record.get(item_id)
        if record:
            record["rrf_score"] = rrf_score
            candidates.append(record)

    reranker_disabled = os.getenv("AURA_DISABLE_RERANKER", "false").lower() in {
        "1", "true", "yes"
    }
    if not use_reranker or reranker_disabled:
        # Preserve hybrid RRF order when reranking is disabled or unavailable.
        return candidates[:top_k]

    # Cross-Encoder is CPU-bound; run it in a worker thread to avoid
    # blocking FastAPI's event loop while scoring candidate passages.
    reranked = await asyncio.to_thread(
        rerank_candidates,
        question,
        candidates,
    )

    return reranked[:top_k]


async def retrieve_context(
    question: str,
    document_id: str | None,
    top_k: int = 5,
):
    if not document_id:
        return None

    chunks = await retrieve_chunks(question, document_id, top_k)

    if not chunks:
        return (
            "No relevant text passages were found in the currently selected PDF. "
            "Do not use or refer to any other uploaded PDF. Tell the user that "
            "the selected PDF did not provide enough searchable information."
        )

    context_parts = []
    for item in chunks:
        metadata = item["metadata"]
        reranker_score = item.get("rerank_score")
        reranker_label = f"{reranker_score:.5f}" if reranker_score is not None else "disabled"
        context_parts.append(
            f"[Source: {metadata.get('source', 'Unknown PDF')}; "
            f"PDF page: {metadata.get('page', 'unknown')}; "
            f"chunk ID: {item['id']}; "
            f"reranker score: {reranker_label}; "
            f"hybrid RRF score: {item['rrf_score']:.5f}]\n"
            f"{item['text']}"
        )

    return "\n\n---\n\n".join(context_parts)


def list_document_chunks(document_id: str):
    stored = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"],
    )
    return [
        {
            "chunk_id": item_id,
            "text_preview": (text or "")[:350],
            "page": (metadata or {}).get("page"),
            "source": (metadata or {}).get("source"),
        }
        for item_id, text, metadata in zip(
            stored.get("ids") or [],
            stored.get("documents") or [],
            stored.get("metadatas") or [],
        )
    ]
