"""Circuits pack: registers itself on import."""
from ...core.registry import register_pack
from .pack import CircuitsPack

register_pack(CircuitsPack, "circuits")

__all__ = ["CircuitsPack"]
