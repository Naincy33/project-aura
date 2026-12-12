import uuid
from pathlib import Path

import chromadb
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY

# Resolve the database path relative to the backend directory,
# so starting Uvicorn from another working directory won't create another DB.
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


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150):
    """Split text into overlapping chunks."""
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


async def create_embeddings(texts: list[str], task_type: str):
    response = await client.aio.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [item.values for item in response.embeddings]


async def index_document(text: str, filename: str, document_id: str | None = None):
    """Index one PDF using a stable per-document ID."""
    document_id = document_id or str(uuid.uuid4())
    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No extractable text found in this PDF.")

    for start in range(0, len(chunks), 32):
        batch = chunks[start:start + 32]
        vectors = await create_embeddings(batch, "RETRIEVAL_DOCUMENT")

        ids = [str(uuid.uuid4()) for _ in batch]
        metadatas = [
            {
                "source": filename,
                "document_id": document_id,
                "chunk": start + i,
            }
            for i in range(len(batch))
        ]

        collection.add(
            ids=ids,
            documents=batch,
            embeddings=vectors,
            metadatas=metadatas,
        )

    return {"document_id": document_id, "chunks": len(chunks)}


async def retrieve_context(
    question: str,
    document_id: str | None = None,
    top_k: int = 5,
):
    """
    Retrieve only from the explicitly selected PDF.
    With no document_id, no uploaded document context is injected.
    """
    if not document_id:
        return ""

    count = collection.count()
    if count == 0:
        return ""

    query_vectors = await create_embeddings(
        [question],
        "RETRIEVAL_QUERY",
    )

    # Use Chroma's metadata filter to isolate the selected document.
    results = collection.query(
        query_embeddings=query_vectors,
        n_results=min(top_k, count),
        where={"document_id": document_id},
        include=["documents", "metadatas", "distances"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    context_parts = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        context_parts.append(
            f"[Source: {metadata.get('source', 'Unknown PDF')}; "
            f"chunk: {metadata.get('chunk', '?')}; "
            f"distance: {distance:.4f}]\n{document}"
        )

    return "\n\n---\n\n".join(context_parts)
