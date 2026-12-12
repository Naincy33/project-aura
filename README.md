# AURA — AI-Powered Research Intelligence & PDF Assistant

<p align="center">
  <strong>Read, Understand, Analyze & Verify Research Documents with AI.</strong>
</p>

<p align="center">
  AURA is an AI-powered research assistant that combines Large Language Models, Hybrid Retrieval-Augmented Generation (RAG), semantic search, Cross-Encoder reranking, and claim-level hallucination detection to deliver evidence-backed answers from PDF documents.
</p>

---

## Overview

Research papers and technical documents often contain complex methodologies, mathematical concepts, experimental results, and large amounts of information. Finding relevant information and verifying whether an AI-generated answer is actually supported by a document can be time-consuming.

**AURA (AI Understanding, Research & Analysis)** aims to simplify this process.

It allows users to upload PDF documents, ask natural-language questions, retrieve relevant passages, and verify factual claims against the original document.

Unlike a basic PDF chatbot, AURA focuses on both answer generation and evidence verification.

## Key Features

### 1. AI-Powered Conversational Assistant
- Natural-language conversations powered by Google Gemini.
- Context-aware responses.
- Streaming AI responses.
- Markdown-based answer rendering.

### 2. PDF Document Intelligence
- Upload PDF documents up to 50 MB.
- Extract text and divide documents into searchable chunks.
- Generate semantic embeddings.
- Store document chunks in persistent ChromaDB storage.
- Retrieve information from the selected document.

### 3. Hybrid Retrieval-Augmented Generation (RAG)

AURA combines semantic vector retrieval with traditional keyword-based retrieval to improve document search.

**Retrieval pipeline:**

1. User submits a question.
2. Gemini generates query embeddings.
3. ChromaDB performs semantic vector retrieval.
4. BM25 performs keyword-based retrieval.
5. Reciprocal Rank Fusion (RRF) combines both rankings.
6. A Cross-Encoder reranks the retrieved candidates.
7. Relevant passages are passed to Gemini for answer generation.

**Hybrid retrieval architecture:**

`Query → Vector Search + BM25 → RRF → Cross-Encoder → Relevant Context → Gemini`

### 4. Cross-Encoder Reranking
- Uses `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Scores query-passage relevance.
- Reranks candidate passages after hybrid retrieval.
- Runs locally on CPU.

### 5. RAG Evaluation Dashboard

AURA includes a retrieval evaluation module to compare baseline hybrid retrieval against hybrid retrieval with Cross-Encoder reranking.

Evaluation metrics:
- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG@K)
- Average retrieval latency

The evaluation uses manually labelled relevant chunk IDs as ground truth.

### 6. Claim-Level Hallucination Detection

AURA includes an evidence-based answer verification engine.

It:
- Breaks an AI-generated answer into individual factual claims.
- Evaluates each claim against retrieved PDF passages.
- Classifies claims as:
  - **Directly Supported**
  - **Inferred**
  - **Unsupported**
- Identifies relevant evidence chunks.
- Extracts quotations directly from retrieved document text.
- Attaches source filenames, page numbers, and chunk IDs.
- Rejects invalid evidence references.
- Calculates claim-level support counts and an overall assessment.

**Verification pipeline:**

`Generated Answer → Claim Extraction → Evidence Selection → Citation Validation → Verification Report`

The verification process uses deterministic evidence extraction so that displayed quotations come from the actual retrieved document text rather than model-generated paraphrases.

### 7. Evidence-First Verification Dashboard

The dashboard provides:
- Supported, inferred, and unsupported claim counts.
- Claim-wise verification status.
- Evidence confidence estimates.
- Original PDF page references.
- Verbatim evidence excerpts.
- Chunk identifiers.
- Citation validation statistics.

---

## System Architecture

```text
                    USER
                      |
                      v
              REACT FRONTEND
                      |
                      v
               FASTAPI BACKEND
                      |
          +-----------+-----------+
          |                       |
          v                       v
     CHAT SERVICE             PDF SERVICE
          |                       |
          v                       v
       GEMINI              TEXT EXTRACTION
                                  |
                                  v
                            TEXT CHUNKING
                                  |
                                  v
                          GEMINI EMBEDDINGS
                                  |
                                  v
                              CHROMADB

              HYBRID RETRIEVAL PIPELINE
                         |
             +-----------+-----------+
             |                       |
             v                       v
       VECTOR SEARCH               BM25
             |                       |
             +-----------+-----------+
                         |
                         v
                   RRF FUSION
                         |
                         v
                 CROSS-ENCODER
                    RERANKING
                         |
                         v
                 RETRIEVED CONTEXT
                         |
                         v
                    GEMINI LLM
                         |
                         v
                  GENERATED ANSWER
                         |
                         v
                HALLUCINATION CHECK
                         |
                         v
               CLAIM-LEVEL REPORT
```

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript |
| UI | CSS, Lucide React |
| Backend | Python, FastAPI |
| LLM | Google Gemini |
| Embeddings | Gemini Embedding API |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Ranking Algorithm | Reciprocal Rank Fusion |
| Reranking | Sentence Transformers, Cross-Encoder |
| PDF Processing | PyPDF |
| API Communication | REST API |

## RAG Configuration

| Parameter | Configuration |
|---|---|
| Embedding Model | `gemini-embedding-001` |
| Chunk Size | 1000 characters |
| Chunk Overlap | 150 characters |
| Embedding Batch Size | 32 |
| Keyword Retrieval | BM25 |
| Hybrid Fusion | RRF |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Reranker Device | CPU |
| Vector Database | ChromaDB |
| Maximum PDF Size | 50 MB |

## Project Structure

```text
project-aura/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   │
│   │   ├── rag/
│   │   │   ├── vector_store.py
│   │   │   └── evaluation.py
│   │   │
│   │   └── services/
│   │       ├── llm.py
│   │       └── hallucination.py
│   │
│   ├── data/
│   │   └── chroma/
│   │
│   ├── requirements.txt
│   └── .env
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── ...
│   │
│   └── package.json
│
└── README.md
```

## Installation & Setup

### Prerequisites

- Python 3.10+
- Node.js and npm
- Google Gemini API key
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Naincy33/project-aura.git

cd project-aura
```

### 2. Backend Setup

```bash
cd backend

python -m venv venv
```

Activate the virtual environment.

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file inside the `backend` directory.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Replace the API key with your own Google Gemini API key.

### 4. Start the Backend

From the `backend` directory:

```bash
python -m uvicorn app.main:app --reload
```

Backend API:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 5. Frontend Setup

Open a new terminal:

```bash
cd frontend

npm install

npm run dev
```

Open the local Vite URL displayed in the terminal, normally:

`http://localhost:5173`

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Backend health check |
| POST | `/chat` | Generate AI chat response |
| POST | `/chat/stream` | Stream AI responses |
| POST | `/documents/upload` | Upload and index PDF |
| GET | `/rag/documents/{document_id}/chunks` | Retrieve document chunks |
| POST | `/rag/verify` | Verify answer claims against PDF evidence |
| POST | `/rag/evaluate` | Evaluate hybrid retrieval |
| POST | `/rag/evaluate/compare` | Compare baseline and reranked retrieval |

### Example: Hallucination Verification

**POST** `/rag/verify`

Request:

```json
{
  "question": "What architecture does the paper use?",
  "answer": "The paper uses a SiamHRnet-OCR architecture with a shared HRNet backbone.",
  "document_id": "YOUR_DOCUMENT_ID",
  "top_k": 8
}
```

The endpoint returns:
- Extracted claims.
- Claim verification statuses.
- Evidence excerpts.
- Source and page information.
- Chunk IDs.
- Citation validation statistics.
- Overall assessment.

## Current Limitations

- Scanned PDFs without selectable text are not supported yet; OCR is not enabled.
- PDF processing currently focuses on text extraction.
- Image, chart, and complex table understanding is not yet implemented.
- Hallucination verification depends on retrieved evidence and model-based claim classification.
- Confidence estimates are model-generated evidence-strength estimates, not calibrated probabilities.
- Retrieval evaluation requires manually labelled relevant chunk IDs.
- The current backend uses local persistent ChromaDB storage.

## Future Enhancements

The following capabilities are planned:

- Automatic hallucination verification after answer generation.
- Multi-PDF conversational analysis.
- Research paper comparison.
- Research gap identification.
- Research paper reproduction assistant.
- Contradiction detection across documents.
- AI-powered dataset intelligence.
- Mathematical equation understanding.
- Architecture diagram and chart analysis.
- Interactive citation network visualization.
- Research experiment planning.

## Vision

AURA aims to evolve into an AI-powered research intelligence platform that goes beyond retrieving information.

Its long-term goal is to help researchers understand complex documents, investigate scientific claims, reproduce research methodologies, and make evidence-driven decisions.

**The core principle: Every answer should be traceable, evidence-backed, and verifiable.**

---

## Author

**Naincy**

GitHub: [@Naincy33](https://github.com/Naincy33)

Project Repository: [Naincy33/project-aura](https://github.com/Naincy33/project-aura)

---

<p align="center">
  <strong>AURA — Turning Documents into Verifiable Intelligence.</strong>
</p>
