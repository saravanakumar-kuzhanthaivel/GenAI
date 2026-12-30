from dotenv import load_dotenv
from pathlib import Path
from os import getenv
GENAI_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(GENAI_ROOT / ".env")

def get_openai_api_key() -> str:
    """
    Get the OpenAI API key from the environment variables.
    Returns:
        str: The OpenAI API key.
    """  
    api_key = getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables.")
    return api_key