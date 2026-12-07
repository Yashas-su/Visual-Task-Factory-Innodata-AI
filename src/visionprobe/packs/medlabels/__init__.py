"""Medication labels pack: registers itself on import."""
from ...core.registry import register_pack
from .pack import MedLabelsPack

register_pack(MedLabelsPack, "medlabels")

__all__ = ["MedLabelsPack"]
