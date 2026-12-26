# Document RAG Assistant

A local full-stack RAG application with:
- Streamlit frontend
- FastAPI backend
- FAISS as the only database/vector index
- Local filesystem for original uploaded files
- HuggingFace `all-MiniLM-L6-v2` embeddings
- Ollama or OpenAI for answer generation

## Architecture and storage

FAISS stores document vectors and LangChain's associated document store/metadata. Original uploaded files are kept under `storage/documents/`.

Chat history is held in Streamlit session state. It is not durable across browser sessions or server restarts. No PostgreSQL or other database is used.

## Requirements

- Python 3.11
- Ollama installed for local inference, with `ollama pull llama3.1:8b`
- OpenAI API key only if using OpenAI
- Internet access for initial Python package and HuggingFace model downloads

## Setup on Windows CMD

From the project root:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
copy .env.example .env
```

Edit `.env`. Set `OPENAI_API_KEY` if you want OpenAI support.

Install backend dependencies:

```cmd
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

Install frontend dependencies:

```cmd
pip install -r frontend\requirements.txt
```

## Start Ollama

If using Ollama:

```cmd
ollama pull llama3.1:8b
ollama serve
```

If Ollama is already running as a Windows service/application, you do not need to start it again.

## Start the backend

Open CMD window 1 in the project root:

```cmd
.venv\Scripts\activate
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

API documentation:
- http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/api/health

## Start the frontend

Open CMD window 2 in the project root:

```cmd
.venv\Scripts\activate
streamlit run frontend\app.py
```

Open the Streamlit URL printed in the terminal, usually http://localhost:8501.

## First use

1. Open the Streamlit app.
2. Upload one or more PDF, DOCX or TXT files in the sidebar.
3. Wait for document processing and FAISS indexing to finish.
4. Select Ollama or OpenAI.
5. Ask a question in the chat box.

Uploaded files are saved in `storage/documents/`. FAISS files are saved in `storage/faiss_index/`. On later backend starts, the existing FAISS index is loaded rather than rebuilding document embeddings.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Backend and FAISS status |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/documents/upload` | Upload and index documents |
| DELETE | `/api/documents/{document_id}` | Delete a document and rebuild FAISS |
| POST | `/api/chat` | Retrieve context and generate an answer |

## Important limitations before production deployment

This is a runnable development baseline, not a fully hardened public production deployment.

- FAISS is a local, single-node index. Multiple backend workers/replicas must not write to the same index directory concurrently.
- The in-process lock protects writes only within one backend process. Run one Uvicorn worker for this baseline.
- Pickle-based FAISS loading is enabled because LangChain stores its docstore locally. Only load index files created by this trusted application.
- Add authentication, authorization, HTTPS, rate limits, malware scanning, stronger upload validation, backups and operational monitoring before exposing it publicly.
- The document deletion endpoint rebuilds the full index from remaining uploaded files; this is simple and correct for a small lab, but can be expensive for a large corpus.
- Chat history is session-only. Persistent chat history would require another storage mechanism; this project deliberately does not add another database.
- Scanned/image-only PDFs need OCR, which is not included.
- For a multi-user deployment, implement per-user or per-tenant FAISS indexes and access controls before allowing users to upload private documents.

## FAISS safety

`allow_dangerous_deserialization=True` is used when loading the locally generated FAISS index because LangChain's local docstore uses pickle serialization. Never load an index supplied by an untrusted party.

## Docker deployment

See [DOCKER_GUIDE.md](DOCKER_GUIDE.md) for Dockerfiles, Docker Compose build/run commands, runtime environment configuration, Ollama host connectivity, persistent volumes and troubleshooting.
