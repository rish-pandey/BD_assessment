"""LLM provider abstraction (Ollama local / Groq hosted, one interface)."""

from src.llm.provider import LLMProvider, get_llm

__all__ = ["LLMProvider", "get_llm"]
