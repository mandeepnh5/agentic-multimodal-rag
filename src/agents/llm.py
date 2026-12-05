"""Shared local LLM (Ollama via LangChain) + a simple completion helper.

The orchestration is LangGraph; each "agent" is a graph node that calls this one
resident ChatOllama model with a role-specific system prompt. temperature=0 for
reproducibility.
"""

from __future__ import annotations

import config
from src.errors import ollama_error

_LLM = None


def get_llm():
    """Cached LangChain ChatOllama pointed at the local Ollama chat model."""
    global _LLM
    if _LLM is None:
        from langchain_ollama import ChatOllama

        _LLM = ChatOllama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0,
            # Set explicitly: Ollama's default varies by machine, and text past
            # the limit is dropped without an error.
            num_ctx=config.OLLAMA_NUM_CTX,
        )
    return _LLM


def llm_complete(prompt: str, system: str | None = None) -> str:
    """Invoke the chat model and return its text content."""
    messages: list[tuple[str, str]] = []
    if system:
        messages.append(("system", system))
    messages.append(("human", prompt))
    try:
        resp = get_llm().invoke(messages)
    except Exception as exc:
        raise ollama_error(config.OLLAMA_MODEL, exc) from exc
    return str(getattr(resp, "content", resp)).strip()
