
import logging

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from io import BytesIO
from fastapi import UploadFile, File
from pypdf import PdfReader

from app.rag.vector_store import (
    index_document,
    retrieve_context
)

from app.services.llm import generate_response, stream_response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AURA AI Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    messages: list[Message]

@app.get("/")
async def home():
    return {"status": "online", "assistant": "AURA"}


@app.post("/chat")
async def chat(request: ChatRequest):

    if not request.messages:
        raise HTTPException(400, "Messages cannot be empty")

    history = [
        message.model_dump()
        for message in request.messages[-20:]
    ]

    try:
        question = history[-1]["content"]

        context = await retrieve_context(question)

        reply = await generate_response(
            history,
            context=context
        )

        return {"reply": reply}

    except Exception:
        logger.exception("Chat request failed")
        raise HTTPException(502, "AI service failed")


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):

    if not request.messages:
        raise HTTPException(400, "Messages cannot be empty")

    history = [
        message.model_dump()
        for message in request.messages[-20:]
    ]

    async def generate():
        try:
            question = history[-1]["content"]

            context = await retrieve_context(question)

            async for chunk in stream_response(
                history,
                context=context
            ):
                yield chunk

        except Exception:
            logger.exception("Streaming request failed")
            yield "\n\n[AI service error]"

    return StreamingResponse(
        generate(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    if file.content_type != "application/pdf":
        raise HTTPException(
            400,
            "Only PDF files are supported"
        )

    content = await file.read()

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            413,
            "PDF must be smaller than 10 MB"
        )

    try:
        reader = PdfReader(BytesIO(content))

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

        if not text.strip():
            raise HTTPException(
                400,
                "No extractable text found in PDF"
            )

        chunk_count = await index_document(
            text,
            file.filename or "uploaded.pdf"
        )

        return {
            "message": "Document indexed successfully",
            "filename": file.filename,
            "pages": len(reader.pages),
            "chunks": chunk_count
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("PDF processing failed")
        raise HTTPException(
            500,
            "Failed to process PDF"
        )
