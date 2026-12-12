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

from app.rag.vector_store import index_document, retrieve_context
from app.services.llm import generate_response, stream_response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aura")

app = FastAPI(
    title="AURA AI Assistant",
    description="Gemini-powered assistant with PDF-aware RAG",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    # Only this selected PDF is searched. None means general chat.
    document_id: str | None = None


def get_history(request: ChatRequest):
    history = [message.model_dump() for message in request.messages[-20:]]

    if history[-1]["role"] != "user":
        raise HTTPException(
            status_code=400,
            detail="The last message must be from the user.",
        )

    return history


@app.get("/")
async def home():
    return {"status": "online", "assistant": "AURA"}


@app.post("/chat")
async def chat(request: ChatRequest):
    history = get_history(request)

    try:
        context = await retrieve_context(
            question=history[-1]["content"],
            document_id=request.document_id,
        )

        reply = await generate_response(
            history,
            context=context or None,
        )

        return {"reply": reply}

    except Exception:
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=502,
            detail="AI service failed. Check the backend terminal logs.",
        )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    history = get_history(request)

    # Retrieve before starting the stream so retrieval errors return a real
    # HTTP error instead of being hidden inside a successful 200 stream.
    try:
        context = await retrieve_context(
            question=history[-1]["content"],
            document_id=request.document_id,
        )
    except Exception:
        logger.exception("RAG retrieval failed")
        raise HTTPException(
            status_code=502,
            detail="Document retrieval failed. Check backend terminal logs.",
        )

    async def generate():
        try:
            async for token in stream_response(
                history,
                context=context or None,
            ):
                yield token
        except Exception:
            logger.exception("Gemini streaming failed")
            yield "\n\n[AURA encountered an AI service error. Please try again.]"

    return StreamingResponse(
        generate(),
        media_type="text/plain; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "uploaded.pdf").name

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF is empty.",
        )

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="PDF must be 10 MB or smaller.",
        )

    try:
        reader = PdfReader(BytesIO(content), strict=False)

        # Keep each page separate so every indexed chunk can retain its
        # original PDF page number for source citations.
        pages = [
            page.extract_text() or ""
            for page in reader.pages
        ]

        if not any(page.strip() for page in pages):
            raise HTTPException(
                status_code=400,
                detail=(
                    "No selectable text was found. This may be a scanned PDF; "
                    "OCR support is not enabled yet."
                ),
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
        raise HTTPException(
            status_code=500,
            detail="Failed to process and index the PDF.",
        )
    finally:
        await file.close()
