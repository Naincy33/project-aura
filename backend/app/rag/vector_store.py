from pathlib import Path
import uuid

import chromadb
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY

# Keep ChromaDB in backend/data/chroma regardless of the terminal's cwd.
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
    """Split one PDF page into overlapping text chunks."""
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


async def index_document(
    pages: list[str],
    filename: str,
    document_id: str,
):
    """
    Index page-aware chunks. Every chunk carries a document ID and
    the original 1-based PDF page number so retrieval cannot mix PDFs
    and AURA can cite the page containing each retrieved passage.
    """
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


async def retrieve_context(
    question: str,
    document_id: str | None,
    top_k: int = 5,
):
    """
    Search ONLY inside the selected PDF.
    No document_id means general chat and returns no document context.
    """
    if not document_id:
        return None

    query_vectors = await create_embeddings(
        [question],
        "RETRIEVAL_QUERY",
    )

    results = collection.query(
        query_embeddings=query_vectors,
        n_results=min(top_k, max(collection.count(), 1)),
        where={"document_id": document_id},
        include=["documents", "metadatas", "distances"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    if not documents:
        return (
            "No relevant text passages were found in the currently selected PDF. "
            "Do not use or refer to any other uploaded PDF. Tell the user that "
            "the selected PDF did not provide enough searchable information."
        )

    context_parts = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        context_parts.append(
            f"[Source: {metadata.get('source', 'Unknown PDF')}; "
            f"PDF page: {metadata.get('page', 'unknown')}; "
            f"chunk: {metadata.get('chunk', '?')}; "
            f"retrieval distance: {distance:.4f}]\n{document}"
        )

    return "\n\n---\n\n".join(context_parts)
