import logging
import uuid
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

from app.rag.vector_store import (
    index_document,
    list_document_chunks,
    retrieve_chunks,
    retrieve_context,
)
from app.rag.evaluation import aggregate_metrics, evaluate_retrieval
from app.services.llm import generate_response, stream_response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aura")

app = FastAPI(
    title="AURA AI Assistant",
    description="Gemini-powered assistant with hybrid PDF RAG",
    version="2.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    document_id: str | None = None


class RetrievalTestCase(BaseModel):
    question: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    relevant_chunk_ids: list[str] = Field(min_length=1)


class RetrievalEvaluationRequest(BaseModel):
    test_cases: list[RetrievalTestCase] = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=20)


def get_history(request: ChatRequest):
    history = [message.model_dump() for message in request.messages[-20:]]
    if history[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="The last message must be from the user.")
    return history


@app.get("/")
async def home():
    return {"status": "online", "assistant": "AURA", "rag": "hybrid-bm25-vector-rrf"}


@app.post("/chat")
async def chat(request: ChatRequest):
    history = get_history(request)
    try:
        context = await retrieve_context(
            question=history[-1]["content"],
            document_id=request.document_id,
        )
        reply = await generate_response(history, context=context or None)
        return {"reply": reply}
    except Exception:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=502, detail="AI service failed. Check backend logs.")


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    history = get_history(request)
    try:
        context = await retrieve_context(
            question=history[-1]["content"],
            document_id=request.document_id,
        )
    except Exception:
        logger.exception("Hybrid RAG retrieval failed")
        raise HTTPException(status_code=502, detail="Document retrieval failed. Check backend logs.")

    async def generate():
        try:
            async for token in stream_response(history, context=context or None):
                yield token
        except Exception:
            logger.exception("Gemini streaming failed")
            yield "\n\n[AURA encountered an AI service error. Please try again.]"

    return StreamingResponse(
        generate(),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "uploaded.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF must be 10 MB or smaller.")

    try:
        reader = PdfReader(BytesIO(content), strict=False)
        pages = [page.extract_text() or "" for page in reader.pages]
        if not any(page.strip() for page in pages):
            raise HTTPException(
                status_code=400,
                detail="No selectable text found. Scanned PDF OCR is not enabled yet.",
            )

        document_id = str(uuid.uuid4())
        chunk_count = await index_document(
            pages=pages,
            filename=filename,
            document_id=document_id,
        )
        return {
            "success": True,
            "document_id": document_id,
            "filename": filename,
            "pages": len(reader.pages),
            "chunks": chunk_count,
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("PDF processing failed")
        raise HTTPException(status_code=500, detail="Failed to process and index the PDF.")
    finally:
        await file.close()


@app.get("/rag/documents/{document_id}/chunks")
async def get_document_chunks(document_id: str):
    """List chunk IDs and previews so a human can label evaluation examples."""
    try:
        chunks = list_document_chunks(document_id)
        if not chunks:
            raise HTTPException(status_code=404, detail="No chunks found for this document ID.")
        return {"document_id": document_id, "total_chunks": len(chunks), "chunks": chunks}
    except HTTPException:
        raise
    except Exception:
        logger.exception("Could not list document chunks")
        raise HTTPException(status_code=500, detail="Could not list document chunks.")


@app.post("/rag/evaluate")
async def evaluate_rag(request: RetrievalEvaluationRequest):
    """
    Evaluate hybrid retrieval against human-labelled relevant chunk IDs.
    Returns per-query and macro-average Precision@K, Recall@K, MRR and NDCG@K.
    """
    rows = []
    try:
        for case in request.test_cases:
            retrieved = await retrieve_chunks(
                question=case.question,
                document_id=case.document_id,
                top_k=request.k,
            )
            retrieved_ids = [item["id"] for item in retrieved]
            metrics = evaluate_retrieval(
                retrieved_ids=retrieved_ids,
                relevant_ids=case.relevant_chunk_ids,
                k=request.k,
            )
            rows.append({
                "question": case.question,
                "document_id": case.document_id,
                "retrieved_chunk_ids": retrieved_ids,
                "metrics": metrics,
            })

        return {
            "retriever": "Gemini embeddings + BM25 + RRF + local Cross-Encoder reranking",
            "k": request.k,
            "test_case_count": len(rows),
            "macro_average": aggregate_metrics([row["metrics"] for row in rows]),
            "results": rows,
            "note": "Metrics are meaningful only when relevant_chunk_ids are manually labelled ground truth.",
        }
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception:
        logger.exception("RAG evaluation failed")
        raise HTTPException(status_code=500, detail="RAG evaluation failed. Check backend logs.")
