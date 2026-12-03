"""Hugging Face integration (optional extra)."""

from .adapter import HFModel, require_transformers

__all__ = ["HFModel", "require_transformers"]
