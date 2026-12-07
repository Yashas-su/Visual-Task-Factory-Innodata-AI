import pytest

from visionprobe.cli import MOCK_MODELS
from visionprobe.core.config import RunConfig
from visionprobe.factory import load_tasks
from visionprobe.stages import build_all


@pytest.fixture(scope="session")
def small_cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("vp")
    return RunConfig(name="test", seed=7, out_dir=str(root / "data"), cache_dir=str(root / "cache"), n_base_per_pack=10,
                     twin_fraction=0.4, abstain_fraction=0.4, honest_pair_target=4, perturb_subset=1, repeats=3, repeat_subset=4,
                     bootstrap_samples=100, mutation_trials=10, models=MOCK_MODELS)


@pytest.fixture(scope="session")
def dataset(small_cfg):
    build_all(small_cfg)
    return small_cfg.out_dir, load_tasks(small_cfg.out_dir)
