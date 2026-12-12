
import uuid

import chromadb
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY

# Persistent vector database
db = chromadb.PersistentClient(
    path="./data/chroma"
)

collection = db.get_or_create_collection(
    name="aura_documents",
    metadata={"hnsw:space": "cosine"}
)

# Gemini embedding client
client = genai.Client(api_key=GEMINI_API_KEY)

EMBEDDING_MODEL = "gemini-embedding-001"


def chunk_text(text, chunk_size=1000, overlap=150):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


async def create_embeddings(texts, task_type):
    response = await client.aio.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return [
        embedding.values
        for embedding in response.embeddings
    ]


async def index_document(text, filename):

    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No text found in document")

    # Process in batches
    for start in range(0, len(chunks), 50):

        batch = chunks[start:start + 50]

        embeddings = await create_embeddings(
            batch,
            "RETRIEVAL_DOCUMENT"
        )

        ids = [
            str(uuid.uuid4())
            for _ in batch
        ]

        metadatas = [
            {
                "source": filename,
                "chunk": start + i
            }
            for i in range(len(batch))
        ]

        collection.add(
            ids=ids,
            documents=batch,
            embeddings=embeddings,
            metadatas=metadatas
        )

    return len(chunks)


async def retrieve_context(question, top_k=4):

    if collection.count() == 0:
        return ""

    query_embedding = await create_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    documents = results.get("documents", [[]])[0]
    metadata = results.get("metadatas", [[]])[0]

    context_parts = []

    for doc, meta in zip(documents, metadata):
        context_parts.append(
            f"[Source: {meta['source']}]\n{doc}"
        )

    return "\n\n".join(context_parts)
