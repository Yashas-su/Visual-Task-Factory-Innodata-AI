"""YAML run configuration with validation and defaults."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for invalid configuration (message names the offending key)."""


PERTURB_KINDS = ("jpeg", "blur", "downscale", "rotate", "noise", "contrast", "screenshot")


@dataclass
class RunConfig:
    name: str = "quick"
    seed: int = 1234
    out_dir: str = "data/quick"
    packs: list[str] = field(default_factory=lambda: ["charts", "circuits", "medlabels", "floorplans", "documents"])
    extra_pack_modules: list[str] = field(default_factory=list)
    n_base_per_pack: int = 20
    max_attempt_factor: int = 12
    twin_fraction: float = 0.4
    abstain_fraction: float = 0.4
    honest_pairs: bool = True
    honest_pair_target: int = 12
    perturb_kinds: list = field(default_factory=lambda: list(PERTURB_KINDS))
    perturb_severities: list = field(default_factory=lambda: [1, 2, 3])
    perturb_subset: int = 20
    cv_fraction: float = 1.0
    models: list[dict] = field(default_factory=list)
    conditions: list[str] = field(default_factory=lambda: ["direct", "reasoning"])
    repeats: int = 1
    repeat_subset: int = 20
    controls: bool = True
    decomposition: bool = True
    concurrency: int = 8
    max_retries: int = 5
    max_tasks: int | None = None
    audit_tasks: int = 120
    human_audit_seed_tasks: int = 120
    bootstrap_samples: int = 1000
    cache_dir: str = "cache"
    mutation_trials: int = 30

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ConfigError(f"unknown config keys: {sorted(unknown)}")
        cfg = cls(**d)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.n_base_per_pack < 1:
            raise ConfigError("n_base_per_pack must be >= 1")
        if not 0 <= self.twin_fraction <= 1 or not 0 <= self.abstain_fraction <= 1:
            raise ConfigError("twin_fraction/abstain_fraction must be in [0, 1]")
        if self.repeats < 1:
            raise ConfigError("repeats must be >= 1")
        if self.concurrency < 1:
            raise ConfigError("concurrency must be >= 1")
        if not self.packs:
            raise ConfigError("at least one pack is required")

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def load_config(path: str | Path, overrides: dict | None = None) -> RunConfig:
    """Load a YAML config (``quick``/``full`` shortcuts resolve to ``configs/<name>.yaml``)."""
    p = Path(path)
    if not p.exists():
        for base in (Path("configs"), Path(__file__).resolve().parents[3] / "configs"):
            cand = base / (str(path) if str(path).endswith(".yaml") else f"{path}.yaml")
            if cand.exists():
                p = cand
                break
        else:
            raise ConfigError(f"config not found: {path}")
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if overrides:
        d.update({k: v for k, v in overrides.items() if v is not None})
    return RunConfig.from_dict(d)
