"""Floor plans pack: registers itself on import."""
from ...core.registry import register_pack
from .pack import FloorPlansPack

register_pack(FloorPlansPack, "floorplans")

__all__ = ["FloorPlansPack"]
