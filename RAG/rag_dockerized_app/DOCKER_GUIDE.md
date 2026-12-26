# Run the RAG application with Docker Compose (Windows)

This deployment uses exactly two application containers:

- `rag-backend`: FastAPI, LangChain, HuggingFace embeddings and FAISS.
- `rag-frontend`: Streamlit.

Ollama is expected to run on the Windows host. OpenAI is accessed from the backend when selected. FAISS data, uploaded documents and HuggingFace model cache are persisted in Docker named volumes.

## 1. Prerequisites

- Docker Desktop installed and running, using Linux containers.
- Docker Compose v2 (`docker compose version`).
- For local inference: Ollama installed on Windows and the model downloaded:

```powershell
ollama pull llama3.1:8b
```

Start Ollama on Windows and verify it responds at `http://localhost:11434` before selecting Ollama in the app.

## 2. Configure runtime environment variables

From the project root in PowerShell or CMD:

```cmd
copy .env.example .env
```

Edit `.env`. Set `OPENAI_API_KEY` only if you intend to use OpenAI. The `.env` file stays on the host. It is excluded by `.dockerignore` and is not copied into either image. Docker Compose reads it at container startup and supplies its values as runtime environment variables to the backend.

Do not commit `.env` to Git.

## 3. Build both images

From the project root:

```cmd
docker compose build
```

This builds the frontend and backend images. Python 3.11 and each container's dependencies are installed inside their respective images from:

- `backend/requirements.txt`
- `frontend/requirements.txt`

The HuggingFace embedding model is downloaded on first backend use and cached in a persistent Docker volume. The first model download can take time.

## 4. Start the application

```cmd
docker compose up -d
```

Check status:

```cmd
docker compose ps
```

Follow logs:

```cmd
docker compose logs -f backend
```

In another terminal:

```cmd
docker compose logs -f frontend
```

## 5. Open the application

- Streamlit: http://localhost:8501
- FastAPI Swagger: http://localhost:8000/docs
- Backend health: http://localhost:8000/api/health

Upload PDF, DOCX or TXT files through Streamlit, then ask questions. Select Ollama or OpenAI in the sidebar.

## 6. How the containers communicate

The frontend calls `http://backend:8000` using the Compose service name `backend`. Do not use `localhost:8000` inside the frontend container: localhost would refer to the frontend container itself.

The backend reaches Ollama on the Windows host through `http://host.docker.internal:11434`. Ollama is not a third container in this two-container design.

## 7. Persistent data

Docker Compose creates these named volumes:

- `rag_application_storage`: uploaded files and FAISS index.
- `rag_huggingface_cache`: downloaded embedding model files.

Inspect volumes:

```cmd
docker volume ls
```

Stopping/removing containers does not remove named volumes:

```cmd
docker compose down
```

Start again and reuse the same index:

```cmd
docker compose up -d
```

WARNING: This command deletes persistent volumes and all indexed/uploaded data:

```cmd
docker compose down -v
```

Do not use `-v` unless you intentionally want to remove the stored documents, FAISS index and model cache.

## 8. Rebuild after code changes

```cmd
docker compose up -d --build
```

## 9. Troubleshooting

### Ollama connection error

- Confirm Ollama is running on Windows.
- Confirm `ollama list` shows `llama3.1:8b`.
- Confirm the backend container uses `OLLAMA_BASE_URL=http://host.docker.internal:11434`.
- Check `docker compose logs backend`.

### OpenAI authentication error

- Check the host `.env` contains a valid `OPENAI_API_KEY`.
- Recreate the backend container after changing `.env`:

```cmd
docker compose up -d --force-recreate backend
```

### Frontend cannot reach backend

- Check `docker compose ps` and backend health.
- The frontend's `BACKEND_URL` must be `http://backend:8000` inside Compose.

### Check FAISS status

Open `http://localhost:8000/api/health`.

## 10. Security notes

- `.env` is not copied into the image. Runtime environment variables are still visible to Docker administrators through container inspection; use Docker secrets or an external secret manager for a hardened production environment.
- FAISS loading uses pickle-backed local metadata. Only load indexes created by this trusted application.
- This deployment runs one Uvicorn worker because the current FAISS persistence implementation is local and process-locked, not distributed.
- Add authentication, TLS, upload malware scanning, request limits, backups and monitoring before exposing the application publicly.
