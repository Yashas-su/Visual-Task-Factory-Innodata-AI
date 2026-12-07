"""Structured documents pack (invoices, statements, manifests): registers itself on import."""
from ...core.registry import register_pack
from .pack import DocumentsPack

register_pack(DocumentsPack, "documents")

__all__ = ["DocumentsPack"]
