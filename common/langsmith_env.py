import os
from pathlib import Path
from urllib.parse import urlparse
from dotenv import load_dotenv


def _require_env(primary: str, legacy: str | None = None, default: str | None = None) -> str:
    value = os.getenv(primary)
    if (value is None or not value.strip()) and legacy:
        value = os.getenv(legacy)
    if (value is None or not value.strip()) and default is not None:
        value = default

    if value is None or not value.strip():
        sources = f"{primary} or {legacy}" if legacy else primary
        raise EnvironmentError(f"Missing required environment variable: {sources}")

    return value.strip()


def configure_langsmith_env(env_file: str | Path | None = None, override: bool = False) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    target_env = Path(env_file) if env_file is not None else repo_root / ".env"

    if not target_env.is_file():
        raise FileNotFoundError(f"Shared .env file not found at: {target_env}")

    load_dotenv(dotenv_path=target_env, override=override)

    # 1. Tracing flag
    tracing = _require_env("LANGSMITH_TRACING", legacy="LANGCHAIN_TRACING_V2", default="true").lower()
    if tracing not in {"true", "false", "1", "0"}:
        raise ValueError(f"Invalid tracing flag '{tracing}'. Expected one of: true, false, 1, 0.")
    normalized_tracing = "true" if tracing in {"true", "1"} else "false"
    os.environ["LANGSMITH_TRACING"] = normalized_tracing
    os.environ["LANGCHAIN_TRACING_V2"] = normalized_tracing

    # 2. Endpoint
    endpoint = _require_env(
        "LANGSMITH_ENDPOINT",
        legacy="LANGCHAIN_ENDPOINT",
        default="https://api.smith.langchain.com",
    )
    parsed = urlparse(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid LANGSMITH_ENDPOINT URL: '{endpoint}'")
    os.environ["LANGSMITH_ENDPOINT"] = endpoint

    # 3. API key
    api_key = _require_env("LANGSMITH_API_KEY", legacy="LANGCHAIN_API_KEY")
    if api_key.lower() in {"changeme", "your_api_key", "todo"}:
        raise ValueError("LANGSMITH_API_KEY appears to be a placeholder value.")
    os.environ["LANGSMITH_API_KEY"] = api_key

    # 4. Project name
    project = _require_env(
        "LANGSMITH_PROJECT",
        legacy="LANGCHAIN_PROJECT",
        default="genai-rag-practice",
    )
    os.environ["LANGSMITH_PROJECT"] = project
