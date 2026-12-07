"""Pack registry: built-in packs are auto-discovered; third-party packs register themselves."""
from __future__ import annotations

import importlib
from typing import Callable

from .pack import DomainPack

_REGISTRY: dict[str, Callable[[], DomainPack]] = {}
BUILTIN_PACKS = ("charts", "circuits", "medlabels", "floorplans", "documents")


class PackError(KeyError):
    """Raised for unknown/duplicate packs."""


def register_pack(factory: Callable[[], DomainPack], name: str | None = None) -> None:
    """Register a pack factory (usually the pack class) under ``name``."""
    pack_name = name or factory().name
    if not pack_name:
        raise PackError("pack has no name")
    _REGISTRY[pack_name] = factory


def load_builtin_packs() -> None:
    for n in BUILTIN_PACKS:
        if n not in _REGISTRY:
            importlib.import_module(f"visionprobe.packs.{n}")


def load_extra_pack(module: str) -> None:
    """Import a module that calls :func:`register_pack` on import."""
    importlib.import_module(module)


def get_pack(name: str) -> DomainPack:
    load_builtin_packs()
    if name not in _REGISTRY:
        raise PackError(f"unknown pack {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def available_packs() -> list[str]:
    load_builtin_packs()
    return sorted(_REGISTRY)
