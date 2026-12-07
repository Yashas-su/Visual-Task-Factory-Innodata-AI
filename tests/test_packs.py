"""Every pack, every template: V1/V3 solvers agree, geometry solver agrees, layout clean, CV agrees, twins flip, abstention valid."""
import json
import random
from collections import Counter

import pytest

from visionprobe.core import DomainPack, TemplateDef, get_pack, register_pack
from visionprobe.core.answers import answers_equal
from visionprobe.core.pack import Rendered, _inter_area
from visionprobe.core.registry import load_extra_pack, load_builtin_packs
from visionprobe.core.rng import make_rng
from visionprobe.factory import roundtrip
from visionprobe.verify.checks import abstention_valid, verify_candidate

PACKS = ["charts", "circuits", "medlabels", "floorplans", "documents"]
N = 14


def _candidates(pack, per_t, tag):
    for t in pack.templates():
        got, i = 0, 0
        while got < per_t and i < per_t * 40:
            i += 1
            rng = make_rng(tag, pack.name, t.id, i)
            spec = roundtrip(pack.generate_spec(rng, i % 3 + 1))
            if not t.applicable(spec):
                continue
            p = t.instantiate(spec, rng)
            if p is None:
                continue
            p = roundtrip(p)
            ok, _ = t.margin_ok(spec, p)
            if not ok:
                continue
            got += 1
            yield t, spec, p, rng, i


@pytest.mark.parametrize("name", PACKS)
def test_pack_templates_verified(name):
    pack = get_pack(name)
    seen = Counter()
    stats = Counter()
    for t, spec, p, rng, i in _candidates(pack, N, "tp"):
        r = pack.render(spec, i)
        assert r.image.size[0] > 100
        v = verify_candidate(pack, t, spec, p, r)
        stats[v.stage or "ok"] += 1
        assert v.ok or v.stage == "V6:geometry", (t.id, v.stage, v.reason)
        if not v.ok:
            continue
        seen[t.id] += 1
        assert v.v3 == "agree" and v.v2 == "agree"
        # answer type sanity and determinism of rendering
        assert pack.render(spec, i).image.tobytes() == r.image.tobytes()
        assert isinstance(t.question(spec, p), str) and t.answer_type in ("numeric", "integer", "boolean", "categorical", "multiple_choice", "set", "ordered_list")
        t.features(spec, p); t.answer_space(spec, p); t.difficulty_hint(spec, p); t.choices(spec, p); t.tolerance(spec, p); t.universe(spec, p)
        for sq in t.subquestions(spec, p):
            assert sq.to_dict()["question"]
    assert set(seen) == {t.id for t in pack.templates()}, f"templates never verified: {set(t.id for t in pack.templates()) - set(seen)}"
    assert stats["V6:geometry"] <= 0.1 * sum(stats.values())


@pytest.mark.parametrize("name", PACKS)
def test_pack_twins_and_abstention(name):
    pack = get_pack(name)
    flips, abst_ok, abst_n = 0, 0, 0
    for t, spec, p, rng, i in _candidates(pack, 8, "tw"):
        r = pack.render(spec, i)
        v = verify_candidate(pack, t, spec, p, r)
        if not v.ok:
            continue
        for desc, s2 in t.edits(spec, p, rng):
            s2 = roundtrip(s2)
            if not t.applicable(s2):
                continue
            r2 = pack.render(s2, i)
            v2 = verify_candidate(pack, t, s2, p, r2)
            if v2.ok and not answers_equal(t.answer_type, v.answer, v2.answer, t.tolerance(s2, p)):
                flips += 1
                break
        hk = t.hide_key(spec, p)
        if hk:
            sh = roundtrip(pack.with_hide(spec, hk))
            rh = pack.render(sh, i)
            ok, _ = abstention_valid(pack, t, sh, rh, hk, v.answer, p)
            abst_n += 1
            abst_ok += ok
    assert flips >= len(pack.templates()) // 2
    assert abst_n > 0 and abst_ok / abst_n >= 0.5


@pytest.mark.parametrize("name", PACKS)
def test_pack_metadata_and_specs_are_json(name):
    pack = get_pack(name)
    assert pack.risk_weight > 0 and pack.risk_rationale and pack.title
    spec = pack.generate_spec(make_rng("m", name), 2)
    json.dumps(spec)
    assert spec["pack"] == name and spec["hide"] == []
    with pytest.raises(KeyError):
        pack.template_by_id("nope")


def test_charts_honest_pairs():
    pack = get_pack("charts")
    n = 0
    for i in range(200):
        spec = roundtrip(pack.generate_spec(make_rng("h", i), 2))
        tid = pack.pair_template(spec)
        if tid is None:
            continue
        hs = pack.honest_version(spec)
        assert hs is not None and hs.get("distortion") == "none"
        t = pack.template_by_id(tid)
        p = t.instantiate(spec, make_rng("hp", i))
        if p is None:
            continue
        assert pack.honest_version(hs) is None
        n += 1
        if n >= 6:
            break
    assert n >= 3


def test_geometry_issue_detection():
    class P(DomainPack):
        name = "t"
        def templates(self): return []
        def generate_spec(self, rng, d): return {}
        def render(self, spec, seed): raise NotImplementedError
    g = {"canvas": [100, 100], "texts": [
        {"text": "AAAA", "bbox": [0, 0, 50, 10], "size": 12, "role": "a", "meta": {}},
        {"text": "BBBB", "bbox": [10, 0, 60, 10], "size": 12, "role": "b", "meta": {}},
        {"text": "tiny", "bbox": [0, 20, 10, 25], "size": 4, "role": "c", "meta": {}},
        {"text": "off", "bbox": [90, 90, 120, 99], "size": 12, "role": "d", "meta": {}}]}
    issues = P().geometry_issues({}, g)
    kinds = {i.split(":")[0] for i in issues}
    assert {"text_collision", "font_too_small", "text_off_canvas"} <= kinds
    g["texts"][0]["meta"] = {"overlay_ok": True}
    assert not any(i.startswith("text_collision") for i in P().geometry_issues({}, g))
    assert _inter_area([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0
    assert P().evidence_absent({}, g, "x") is False and P().cv_check(None, {}, None, {}) is None
    assert P().honest_version({}) is None and P().pair_template({}) is None


def test_plugin_architecture(tmp_path, monkeypatch):
    """A new domain drops in without touching core code."""
    mod = tmp_path / "myplugin.py"
    mod.write_text('''
from PIL import Image, ImageDraw
from visionprobe.core import DomainPack, TemplateDef, Rendered, register_pack

class CountDots(TemplateDef):
    id = "count_dots"; answer_type = "integer"
    def applicable(self, spec): return True
    def instantiate(self, spec, rng): return {}
    def question(self, spec, p): return "How many dots?"
    def solve_primary(self, spec, p): return spec["n"]
    def solve_secondary(self, spec, p): return sum(1 for _ in range(spec["n"]))
    def solve_geometry(self, spec, geom, p): return len(geom["dots"])

class DotsPack(DomainPack):
    name = "dots"; title = "Dots"; risk_weight = 1.0
    def templates(self): return [CountDots()]
    def generate_spec(self, rng, d): return {"pack": "dots", "n": rng.randint(1, 9), "hide": []}
    def render(self, spec, seed):
        img = Image.new("RGB", (120, 40), "white"); d = ImageDraw.Draw(img); dots = []
        for k in range(spec["n"]):
            d.ellipse([k * 12, 10, k * 12 + 8, 18], fill="black"); dots.append(k)
        return Rendered(img, {"canvas": [120, 40], "texts": [], "dots": dots})

register_pack(DotsPack, "dots")
''')
    monkeypatch.syspath_prepend(str(tmp_path))
    load_extra_pack("myplugin")
    pack = get_pack("dots")
    spec = pack.generate_spec(make_rng("d"), 1)
    t = pack.templates()[0]
    assert verify_candidate(pack, t, spec, {}, pack.render(spec, 1)).ok
