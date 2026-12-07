import json
import random

import pytest

from visionprobe.core import answers as A
from visionprobe.core import io as IO
from visionprobe.core.config import ConfigError, RunConfig, load_config
from visionprobe.core.registry import PackError, available_packs, get_pack, load_builtin_packs
from visionprobe.core.rng import derive_seed, make_np_rng, make_rng
from visionprobe.core.schema import Task
from visionprobe.core.fonts import get_font
from visionprobe.core.logging import get_logger


def test_seed_is_stable_and_distinct():
    assert derive_seed("a", 1) == derive_seed("a", 1)
    assert derive_seed("a", 1) != derive_seed("a", 2)
    assert make_rng("x").random() == make_rng("x").random()
    assert make_np_rng("x").random() == make_np_rng("x").random()


def test_canonical_json_and_hashes(tmp_path):
    a = {"b": 1.0000000001, "a": [1, 2]}
    assert IO.canonical_json(a) == IO.canonical_json({"a": [1, 2], "b": 1.0000000001})
    p = tmp_path / "x.json"
    IO.write_json(p, a, canonical=True)
    assert IO.read_json(p)["a"] == [1, 2]
    assert IO.sha256_file(p) == IO.sha256_bytes(p.read_bytes())
    assert IO.spec_hash(a) == IO.spec_hash(dict(reversed(list(a.items()))))
    IO.write_jsonl(tmp_path / "r.jsonl", [{"i": 1}])
    IO.append_jsonl(tmp_path / "r.jsonl", {"i": 2})
    assert [r["i"] for r in IO.read_jsonl(tmp_path / "r.jsonl")] == [1, 2]
    assert len(list(IO.iter_jsonl(tmp_path / "r.jsonl"))) == 2
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.png").write_bytes(b"x")
    (tmp_path / "manifest.json").write_text("{}")
    m = IO.build_manifest(tmp_path)
    assert "images/a.png" in m["files"] and "manifest.json" not in m["files"]
    assert "python" in IO.environment_info()


def test_numeric_and_equality():
    assert A.numeric_within(10.4, 10, {"abs": 0.5})
    assert not A.numeric_within(11, 10, {"abs": 0.5})
    assert A.numeric_within(10.9, 10, {"rel": 0.1})
    assert A.answers_equal("numeric", 1.0, 1.0000001)
    assert not A.answers_equal("numeric", 1.0, float("nan"))
    assert not A.answers_equal("numeric", "x", 1)
    assert A.answers_equal("integer", "3", 3) and not A.answers_equal("integer", "a", 3)
    assert A.answers_equal("boolean", True, 1)
    assert A.answers_equal("set", ["B", "a"], ["a", "b"])
    assert A.answers_equal("ordered_list", ["a", "b"], ["A", "B"]) and not A.answers_equal("ordered_list", ["b", "a"], ["a", "b"])
    assert A.answers_equal("categorical", "Red.", "red")
    assert A.answers_equal("unanswerable", "Cannot be determined", "cannot be determined")
    assert A.kendall_tau(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert A.kendall_tau(["c", "b", "a"], ["a", "b", "c"]) == 0.0
    assert A.kendall_tau(["a"], ["a"]) == 1.0 and A.kendall_tau(["a"], ["b"]) == 0.0
    assert A.set_f1(set(), set()) == 1.0 and A.set_f1({"a"}, {"b"}) == 0.0
    assert abs(A.set_f1({"a", "b"}, {"b", "c"}) - 0.5) < 1e-9


def test_config_validation(tmp_path):
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"nonsense": 1})
    for bad in ({"n_base_per_pack": 0}, {"twin_fraction": 2}, {"repeats": 0}, {"concurrency": 0}, {"packs": []}):
        with pytest.raises(ConfigError):
            RunConfig.from_dict(bad)
    with pytest.raises(ConfigError):
        load_config("does-not-exist.yaml")
    p = tmp_path / "c.yaml"
    p.write_text("name: t\nn_base_per_pack: 3\n")
    assert load_config(p, {"seed": 5}).seed == 5
    assert load_config("quick").name == "quick" and load_config("full").n_base_per_pack >= 300
    assert RunConfig().to_dict()["seed"] == 1234


def test_registry_and_schema():
    load_builtin_packs()
    assert {"charts", "circuits", "medlabels", "floorplans", "documents"} <= set(available_packs())
    with pytest.raises(PackError):
        get_pack("nope")
    t = Task("i", "p", "t", "base", "i", "q", "integer", 3, "images/i.png", "specs/i.json", 1, "perception")
    assert Task.from_dict({**t.to_dict(), "unknown": 1}) == t


def test_fonts_and_logging(capsys):
    assert get_font(12) is not None and get_font(12, bold=True, mono=True) is not None
    log = get_logger("t")
    log.warning("key sk-ant-abcdefghijklmnopqrstuvwxyz0123456789 here")
    err = capsys.readouterr()
    assert "sk-ant-abcdefghijklmnopqrstuvwxyz0123456789" not in err.out + err.err
