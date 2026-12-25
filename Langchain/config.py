import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
print(f"ROOT_DIR: {ROOT_DIR}")
load_dotenv(ROOT_DIR / ".env")

STORAGE_DIR = ROOT_DIR / "storage"
DOCUMENTS_DIR = STORAGE_DIR / "documents"
VECTORSTORE_DIR = STORAGE_DIR / "faiss_index"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "160"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

for directory in (DOCUMENTS_DIR, VECTORSTORE_DIR):
    directory.mkdir(parents=True, exist_ok=True)
