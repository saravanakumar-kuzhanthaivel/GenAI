from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .rag import (
    answer_question,
    delete_document,
    ingest_file,
    list_indexed_documents,
    load_vector_store,
)
from .schemas import ChatRequest, ChatResponse, HealthResponse

app = FastAPI(
    title="RAG Application API",
    version="1.0.0",
    description="Document RAG backend using FAISS, Ollama and OpenAI.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health():
    store = load_vector_store()
    return HealthResponse(
        status="ok",
        vector_store_ready=store is not None,
        total_vectors=store.index.ntotal if store is not None else 0,
    )


@app.get("/api/documents")
def documents():
    return {"documents": list_indexed_documents()}


@app.post("/api/documents/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    results = []
    for upload in files:
        original_name = Path(upload.filename or "").name
        extension = Path(original_name).suffix.lower()

        if extension not in config.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {original_name}",
            )

        document_id = uuid.uuid4().hex
        safe_name = f"{document_id}__{original_name}"
        destination = config.DOCUMENTS_DIR / safe_name

        size = 0
        try:
            with destination.open("wb") as output:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > config.MAX_UPLOAD_MB * 1024 * 1024:
                        raise HTTPException(
                            status_code=413,
                            detail=f"{original_name} exceeds {config.MAX_UPLOAD_MB} MB.",
                        )
                    output.write(chunk)

            result = ingest_file(destination, document_id)
            result["size_bytes"] = size
            results.append(result)

        except HTTPException:
            destination.unlink(missing_ok=True)
            raise
        except Exception as exc:
            destination.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"{original_name}: {exc}") from exc
        finally:
            await upload.close()

    return {"message": "Document upload and indexing completed.", "results": results}


@app.delete("/api/documents/{document_id}")
def remove_document(document_id: str):
    deleted = delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"message": "Document deleted and FAISS index rebuilt."}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        result = answer_question(
            question=request.question,
            provider=request.provider,
            history=[message.model_dump() for message in request.history],
        )
        return ChatResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG processing failed: {exc}") from exc
