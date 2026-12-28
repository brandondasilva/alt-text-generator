"""Model providers that turn a prompt (and optional image) into text.

Only Ollama for now; a shared provider interface arrives with more adapters.
"""

from .ollama import call_ollama

__all__ = ["call_ollama"]
