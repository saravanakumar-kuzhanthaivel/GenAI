from pydantic import BaseModel, Field
from typing import Literal


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    provider: Literal["ollama", "openai"] = "ollama"
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    provider: str
    search_query: str
    sources: list[dict]


class HealthResponse(BaseModel):
    status: str
    vector_store_ready: bool
    total_vectors: int
