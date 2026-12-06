"""Ollama Cloud web search + fetch plugin — user-installed backend."""
from .provider import OllamaWebSearchProvider


def register(ctx) -> None:
    ctx.register_web_search_provider(OllamaWebSearchProvider())