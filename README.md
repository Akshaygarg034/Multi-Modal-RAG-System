# Multi-Modal RAG System for Document Intelligence

A production-grade **Retrieval-Augmented Generation (RAG)** system for ingesting, processing, and retrieving insights from multi-format documents (PDFs, images, DOCX, TXT).

The system implements a multi-modal pipeline combining OCR, layout-aware chunking, semantic understanding, and vector search to enable accurate, context-aware retrieval with LLM-powered enhancements such as query decomposition and relevance filtering via a scalable microservices architecture.

---

## Architecture Overview

```
                          ┌─────────────────────────┐
                          │     JWT Auth Service     │
                          │       (port 9002)        │
                          └────────────┬────────────┘
                                       │
              ┌────────────────────────┼────────────────────────┐
              │                        │                        │
    ┌─────────▼──────────┐   ┌────────▼─────────┐   ┌─────────▼──────────┐
    │   Store Service     │   │                  │   │  Retrieve Service   │
    │   (port 9013)       │   │     Milvus       │   │   (port 9014)       │
    │                     │──▶│   Vector DB      │◀──│                     │
    │  POST /bundle_store │   │                  │   │ POST /bundle_retrieve│
    └─────────────────────┘   └──────────────────┘   └─────────────────────┘
```

Three FastAPI services running via Gunicorn + Uvicorn workers:

| Service  | Port | Endpoint               | Purpose                     |
|----------|------|------------------------|-----------------------------|
| JWT      | 9002 | `POST /jwt_token_generator` | Generate auth tokens     |
| Store    | 9013 | `POST /bundle_store`   | Document ingestion pipeline |
| Retrieve | 9014 | `POST /bundle_retrieve`| Semantic search & retrieval |

---

## Store Pipeline

```
Input (file/folder) → Acquisition → OCR → Chunking → Cleaning → Embedding → Vector DB
```

1. **Data Acquisition** — Accepts a single file or entire folder. PDFs → per-page PNGs, images copied directly, DOCX/TXT copied as-is.
2. **OCR** — Tesseract (default) or Google Cloud Vision. Processes image files, outputs text + word coordinates.
3. **Chunking** — Layout chunking (YOLOv10) for PDFs/images, semantic chunking (ModernBERT) for DOCX/TXT. Mixed folders run both.
4. **Data Cleaning** — PII anonymization (DeBERTa), gibberish detection, secrets detection via LLM-Guard.
5. **Embedding** — Alibaba-NLP/gte-base-en-v1.5 SentenceTransformer, 768-dim dense vectors.
6. **Vector DB Storage** — Inserts into Milvus with COSINE/HNSW index. Supports `delete_on_key` for document replacement.

## Retrieve Pipeline

```
Query → Connect Milvus → (Query Decomposition via LLM) → Vector Search → Post-Processing → Response
```

1. **Session Management** — New queries create a session; pass `sessionid` back for pagination. Sessions expire after 2 minutes.
2. **Query Decomposition** — LLM splits query into metadata filter + semantic query.
3. **Vector Search** — Embeds query, searches Milvus with optional metadata filter.
4. **Post-Processing** — Metadata filtering, sorting, optional LLM relevancy filtering, deduplication, batched pagination.

---

## Tech Stack

| Category        | Technology                                              |
|-----------------|--------------------------------------------------------|
| Language        | Python 3.11                                             |
| Web Framework   | FastAPI + Gunicorn + Uvicorn                            |
| Vector Database | Milvus (pymilvus 2.5.11)                                |
| ML Framework    | PyTorch, Sentence-Transformers, HuggingFace Transformers |
| OCR             | Tesseract (pytesseract), Google Cloud Vision            |
| PDF Processing  | pdf2image (Poppler)                                     |
| LLM             | Ollama (local) / OpenAI                                 |
| Data Cleaning   | LLM-Guard (PII, Gibberish, Secrets)                     |
| Security        | JWT (python-jose, RSA-2048)                             |

## ML Models

| Model | Purpose |
|-------|---------|
| [DoclayoutYOLO](https://github.com/opendatalab/DocLayout-YOLO) (YOLOv10) | Document layout detection |
| [Alibaba-NLP/gte-base-en-v1.5](https://huggingface.co/Alibaba-NLP/gte-base-en-v1.5) | Text embedding (768-dim) |
| [mirth/chonky_modernbert_base_1](https://huggingface.co/mirth/chonky_modernbert_base_1) | Semantic chunking |
| [lakshyakh93/deberta_finetuned_pii](https://huggingface.co/lakshyakh93/deberta_finetuned_pii) | PII detection |
| [madhurjindal/autonlp-Gibberish-Detector](https://huggingface.co/madhurjindal/autonlp-Gibberish-Detector-492513457) | Gibberish detection |
| [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | Reranking |

## Supported File Types

| Type | Extensions | Processing |
|------|-----------|------------|
| PDF  | `.pdf` | → PNG images → OCR → Layout chunking |
| Image | `.png`, `.jpg`, `.jpeg` | → OCR → Layout chunking |
| Word | `.docx` | → Text extraction → Semantic chunking |
| Text | `.txt` | → Direct read → Semantic chunking |

Both single file and folder inputs are supported.

---

## Setup & Running

### 1. Prerequisites

- Python 3.11+
- Tesseract OCR: `sudo apt install tesseract-ocr`
- Poppler: `sudo apt install poppler-utils`
- Milvus instance running
- An LLM accessible via URL (Ollama or OpenAI)
- Model weights downloaded locally

### 2. Install Dependencies

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Configure `deployment_config/main_config.ini`

Update the following sections with your values:

```ini
[DEFAULT]
api_json = ./deployment_config/input_json.json
debug_folder = ./debug_folder
metadata_tracker = ./metadata_dir/

[VDB_CREDS]
HOST = <milvus-host>
PORT = <milvus-port>
USER = <milvus-username>
P_WORD = <milvus-password>

[MODEL_PATHS]
Models_Path = <path-to-model-weights-directory>

[LLM]
# llama (Ollama) / openai
TYPE = llama

[OLLAMA]
LLM_URL = <ollama-server-url>
MODEL_NAME = <model-name>

[OPENAI]
OPENAI_API_KEY = <your-api-key>
MODEL_NAME = <model-name>
```

### 4. Set Environment Variables

```bash
export CONFIG_FILE_PATH="$(pwd)/deployment_config/main_config.ini"
export ENV_FILE_PATH="$(pwd)/deployment_config/env.ini"
```

### 5. Generate JWT Keys

```bash
./jwt-token.sh
```

### 6. Start Services

```bash
./run.sh
```

This starts all three services (JWT on 9002, Store on 9013, Retrieve on 9014).

---

## Sample Requests

See `sample_store.json` and `sample_ret.json` for request format reference.

All endpoints require a JWT Bearer token. Generate one first:

```bash
curl -X POST http://localhost:9002/jwt_token_generator \
  -F "file=@deployment_config/encrypted_message.pem"
```

Then pass `Authorization: Bearer <token>` header with store/retrieve requests.
