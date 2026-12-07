"""Charts pack: registers itself on import."""
from ...core.registry import register_pack
from .pack import ChartsPack

register_pack(ChartsPack, "charts")

__all__ = ["ChartsPack"]
