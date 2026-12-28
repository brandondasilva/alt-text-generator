"""Model providers. Only Ollama for now; a shared interface arrives with more adapters."""

from .ollama import call_ollama

__all__ = ["call_ollama"]
