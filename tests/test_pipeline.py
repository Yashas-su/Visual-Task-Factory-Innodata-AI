import asyncio
import json
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from urllib.request import Request as UReq, urlopen

import httpx
import pytest
from PIL import Image

from visionprobe.analysis import metrics as M
from visionprobe.analysis.pipeline import analyze, calibration_models
from visionprobe.cli import main as cli_main
from visionprobe.core.io import read_jsonl
from visionprobe.core.schema import UNANSWERABLE
from visionprobe.eval import evaluate, plan_jobs
from visionprobe.eval.runner import Runner, limit_tasks, subquestion_tasks
from visionprobe.factory import load_tasks
from visionprobe.models import MockModel, build_model
from visionprobe.models.base import ModelAdapter, ModelResponse, Request
from visionprobe.models.providers import AnthropicModel, GoogleModel, MissingKeyError, OpenAIModel
from visionprobe.perturb import KINDS, SEVERITIES, apply, describe
from visionprobe.stages import build_all, stage_verify
from visionprobe.verify.audit import audit_stats, cohen_kappa, seed_audit
from visionprobe.verify.determinism import compare_manifests, dataset_manifest
from visionprobe.verify.mutation import run_mutation_tests
from visionprobe.verify.shortcuts import audit as shortcut_audit
from visionprobe.verify.triage import triage


# ------------------------------------------------------------------ dataset
def test_dataset_composition(dataset):
    root, tasks = dataset
    v = {t.variant for t in tasks}
    assert {"base", "twin", "abstain", "perturbed", "honest"} <= v
    assert len({t.pack for t in tasks}) == 5
    assert all((Path(root) / t.image).exists() for t in tasks)
    ids = [t.id for t in tasks]
    assert len(ids) == len(set(ids))
    for t in tasks:
        if t.variant == "abstain":
            assert t.answer == UNANSWERABLE and t.answer_type == "unanswerable"
        if t.variant in ("twin", "abstain", "honest", "perturbed"):
            assert t.base_id in set(ids)
    twins = [t for t in tasks if t.variant == "twin"]
    base = {t.id: t for t in tasks}
    assert all(t.answer != base[t.base_id].answer for t in twins)
    assert (Path(root) / "rejections.jsonl").exists()


def test_determinism_two_independent_builds(small_cfg, dataset, tmp_path):
    cfg2 = replace(small_cfg, out_dir=str(tmp_path / "again"))
    build_all(cfg2)
    cmp = compare_manifests(dataset_manifest(small_cfg.out_dir), dataset_manifest(cfg2.out_dir))
    assert cmp["identical"], cmp
    seed2 = replace(small_cfg, seed=small_cfg.seed + 1, out_dir=str(tmp_path / "other"))
    build_all(seed2)
    assert not compare_manifests(dataset_manifest(small_cfg.out_dir), dataset_manifest(seed2.out_dir))["identical"]


def test_answer_balance_and_oracle_random_same(small_cfg, dataset, tmp_path):
    root, tasks = dataset
    cfg = replace(small_cfg, cache_dir=str(tmp_path / "c"))
    res = tmp_path / "res"
    evaluate(cfg, root, res, tasks)
    recs = M.build_records(tasks, res / "responses.jsonl")
    def acc(m, variants=("base", "twin", "abstain", "honest")):
        rs = [r for r in recs if r["model"] == m and r["condition"] == "direct" and r["image_mode"] == "image" and r["variant"] in variants and r["repeat"] == 0]
        return sum(r["correct"] for r in rs) / len(rs)
    assert acc("mock-oracle") == 1.0
    assert acc("mock-random") < 0.4
    assert acc("mock-always-abstain", ("base", "twin")) == 0.0
    assert acc("mock-always-abstain", ("abstain",)) == 1.0
    same = acc("mock-always-same", ("base",))
    assert 0.1 < same < 0.9


# ------------------------------------------------------------------ verify
def test_verify_stage_and_report(small_cfg, dataset, tmp_path):
    root, tasks = dataset
    cfg = replace(small_cfg, cache_dir=str(tmp_path / "c"))
    res = Path(root) / "results"
    evaluate(cfg, root, res, tasks)
    analyze(cfg, root, res, Path(root) / "reports", tasks)
    v = stage_verify(cfg, res, None, regen=True)
    assert v["reverify"]["n_failures"] == 0 and v["mutation"]["n_failures"] == 0
    assert v["regeneration"]["identical"]
    md = (Path(root) / "reports" / "validation_report.md").read_text()
    for s in ("V9", "V10", "Shortcut audit", "V4", "V8", "No human audit has been performed"):
        assert s in md
    assert 0.0 <= v["shortcuts"]["overall"]["max_majority_share"] <= 1.0


def test_mutation_tests_detect_a_broken_grader(dataset, monkeypatch):
    root, tasks = dataset
    assert run_mutation_tests(tasks, 5)["n_failures"] == 0
    import visionprobe.verify.mutation as mm
    from visionprobe.eval.grading import Grade
    monkeypatch.setattr(mm, "grade", lambda t, txt: Grade(True, True, 1.0, "correct"))  # accept-everything grader
    assert run_mutation_tests(tasks, 5)["n_failures"] > 0
    monkeypatch.setattr(mm, "grade", lambda t, txt: Grade(False, False, 0.0, "wrong"))  # reject-everything grader
    assert run_mutation_tests(tasks, 5)["n_failures"] > 0


def test_shortcut_audit_flags_leaky_text(dataset):
    _, tasks = dataset
    a = shortcut_audit(tasks, min_group=6)
    assert a["overall"]["abstain_questions_identical_to_base"][0] == a["overall"]["abstain_questions_identical_to_base"][1]
    leaky = []
    from copy import deepcopy
    for i in range(40):
        t = deepcopy(tasks[0])
        t.id, t.variant, t.template, t.pack = f"x{i}", "base", "leak", "z"
        t.answer, t.answer_type = i % 2, "integer"
        t.question = f"is it {'odd' if i % 2 else 'even'}?"
        leaky.append(t)
    l = shortcut_audit(leaky)["templates"]["z/leak"]
    assert l["text_lift_over_majority"] > 0.3


def test_audit_seed_kappa_and_stats(dataset):
    _, tasks = dataset
    items, key = seed_audit(tasks, 60, seed=1)
    assert len(items) == 60 and sum(k["is_decoy"] for k in key.values()) == 6
    assert items == seed_audit(tasks, 60, seed=1)[0]
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
    assert cohen_kappa(["a", "b"], ["b", "a"]) == -1.0
    assert cohen_kappa([], []) is None and cohen_kappa(["a"], ["a", "b"]) is None
    perfect = {i["task_id"]: {"verdict": "disagree" if key[i["task_id"]]["is_decoy"] else "agree", "note": ""} for i in items}
    sloppy = {i["task_id"]: {"verdict": "agree", "note": ""} for i in items}
    st = audit_stats(key, {"a": perfect, "b": sloppy})
    assert st["per_auditor"]["a"]["disagree_rate_on_decoys"] == 1.0
    assert st["per_auditor"]["b"]["disagree_rate_on_decoys"] == 0.0
    assert st["pairwise_kappa"]["a~b"]["n"] == 60


def test_audit_app_http(dataset, tmp_path):
    import importlib.util
    from http.server import ThreadingHTTPServer
    spec = importlib.util.spec_from_file_location("audit_server", Path(__file__).parents[1] / "tools/human_audit_app/server.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    root, tasks = dataset
    items, _ = seed_audit(tasks, 12, 0)
    out = tmp_path / "audit" / "bob.json"
    srv = ThreadingHTTPServer(("127.0.0.1", 0), mod.make_handler(Path(root), items, out))
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"VisionProbe human audit" in urlopen(base + "/").read()
        data = json.loads(urlopen(base + "/api/items").read())
        assert len(data["items"]) == 12
        assert urlopen(base + "/img/" + items[0]["image"]).read()[:4] == b"\x89PNG"
        body = json.dumps({"task_id": items[0]["task_id"], "verdict": "agree", "note": "ok"}).encode()
        r = urlopen(UReq(base + "/api/save", body, {"Content-Type": "application/json"}))
        assert json.loads(r.read())["saved"] == 1
        assert json.loads(out.read_text())[items[0]["task_id"]]["verdict"] == "agree"
        for bad in ({"task_id": "nope", "verdict": "agree"}, {"task_id": items[0]["task_id"], "verdict": "maybe"}):
            with pytest.raises(Exception):
                urlopen(UReq(base + "/api/save", json.dumps(bad).encode(), {"Content-Type": "application/json"}))
        with pytest.raises(Exception):
            urlopen(base + "/img/../../etc/passwd")
    finally:
        srv.shutdown()


# ------------------------------------------------------------------ perturbations
def test_perturbations_deterministic_and_sized():
    img = Image.effect_noise((200, 120), 40).convert("RGB")
    for kind in KINDS:
        for sev in SEVERITIES:
            a, b = apply(img, kind, sev, 5), apply(img, kind, sev, 5)
            assert a.size == img.size and a.tobytes() == b.tobytes()
            assert a.tobytes() != img.tobytes()
        assert describe(kind, 1)
    assert apply(img, "noise", 1, 1).tobytes() != apply(img, "noise", 1, 2).tobytes()
    with pytest.raises(ValueError):
        apply(img, "bogus", 1, 0)
    with pytest.raises(ValueError):
        apply(img, "blur", 9, 0)


# ------------------------------------------------------------------ eval harness
class Flaky(ModelAdapter):
    def __init__(self, fail_times, retryable=True):
        super().__init__("flaky")
        self.n, self.fail_times, self.retryable = 0, fail_times, retryable
    async def generate(self, req):
        self.n += 1
        if self.n <= self.fail_times:
            return ModelResponse("", error="http 429", meta={"retryable": self.retryable})
        return ModelResponse("ANSWER: 1", 10, 2, 0.01)


def test_runner_retries_resume_cache(dataset, small_cfg, tmp_path):
    root, tasks = dataset
    cfg = replace(small_cfg, cache_dir=str(tmp_path / "c"), controls=False, decomposition=False, conditions=["direct"], max_tasks=6, max_retries=3)
    sleeps = []
    async def fake_sleep(s): sleeps.append(s)
    m = Flaky(2)
    r = Runner(cfg, root, tmp_path / "r", [m], sleep=fake_sleep)
    jobs = plan_jobs(cfg, tasks)
    c = r.run(jobs)
    assert c["retries"] == 2 and c["errors"] == 0 and len(sleeps) == 2 and sleeps[1] > sleeps[0]
    rows = read_jsonl(tmp_path / "r" / "responses.jsonl")
    assert len(rows) == len(jobs) and all(x["prompt_hash"] and x["grade"] for x in rows)
    # resume: nothing re-called
    calls = m.n
    r2 = Runner(cfg, root, tmp_path / "r", [m], sleep=fake_sleep)
    c2 = r2.run(jobs)
    assert c2["resumed"] == len(jobs) and m.n == calls
    # cache: new results dir, same cache dir -> hits, no new calls
    r3 = Runner(cfg, root, tmp_path / "r3", [m], sleep=fake_sleep)
    c3 = r3.run(jobs)
    assert c3["cache_hits"] == len(jobs) and m.n == calls
    # non-retryable error is recorded, then retried on resume
    bad = Flaky(10 ** 6, retryable=False)
    r4 = Runner(replace(cfg, cache_dir=str(tmp_path / "c4")), root, tmp_path / "r4", [bad], sleep=fake_sleep)
    c4 = r4.run(jobs[:2])
    assert c4["errors"] == 2 and bad.n == 2
    assert all(x["error"] and x["grade"] is None for x in read_jsonl(tmp_path / "r4" / "responses.jsonl"))


def test_runner_survives_adapter_exception(dataset, small_cfg, tmp_path):
    class Boom(ModelAdapter):
        async def generate(self, req): raise RuntimeError("boom")
    root, tasks = dataset
    cfg = replace(small_cfg, controls=False, decomposition=False, conditions=["direct"], max_tasks=2, cache_dir=str(tmp_path / "c"))
    jobs = plan_jobs(cfg, tasks)
    c = Runner(cfg, root, tmp_path / "r", [Boom("boom")]).run(jobs)
    assert c["errors"] == len(jobs)


def test_plan_limits_cost_estimate_and_subq(dataset, small_cfg, tmp_path):
    root, tasks = dataset
    lim = limit_tasks(tasks, 20)
    assert len(lim) == 20 and len({(t.pack, t.variant) for t in lim}) > 5
    assert len(limit_tasks(tasks, None)) == len(tasks)
    cfg = replace(small_cfg, max_tasks=10)
    jobs = plan_jobs(cfg, tasks)
    modes = {j.image_mode for j in jobs}
    assert modes == {"image", "none", "blank"}
    assert len({j.task.id for j in jobs if j.task.variant != "subq"}) <= 10
    assert any(j.task.variant == "subq" for j in jobs) and len(subquestion_tasks(tasks)) > 10
    cfg2 = replace(cfg, models=[{"provider": "mock", "kind": "random", "name": "m", "price_in": 3.0, "price_out": 15.0}], cache_dir=str(tmp_path / "c"))
    est = evaluate(cfg2, root, tmp_path / "res", tasks, dry_run=True)
    assert est["jobs"] == len(jobs) and est["models"]["m"]["input_tokens"] > 0
    assert (tmp_path / "res" / "cost_estimate.json").exists()
    assert not (tmp_path / "res" / "responses.jsonl").exists()
    assert not (Path(root) / "_blank.png").exists()


def test_mock_models_and_factory():
    with pytest.raises(ValueError):
        build_model({"provider": "zzz"})
    from visionprobe.core.schema import Task
    t = Task("t", "p", "tpl", "base", "t", "q", "integer", 1, "i.png", "s", 1, "perception")
    with pytest.raises(ValueError):
        asyncio.run(MockModel("x", "nope").generate(Request(t, "p", None)))


def test_providers_request_shapes_and_keys(tmp_path, monkeypatch):
    img = tmp_path / "i.png"; Image.new("RGB", (8, 8), "red").save(img)
    from visionprobe.core.schema import Task
    t = Task("t", "p", "tpl", "base", "t", "q", "integer", 1, "i.png", "s", 1, "perception")
    req = Request(t, "PROMPT", str(img))
    seen = {}
    def handler_for(resp):
        def h(request: httpx.Request):
            seen["url"], seen["headers"], seen["body"] = str(request.url), dict(request.headers), json.loads(request.content)
            return httpx.Response(200, json=resp)
        return h
    cases = [
        (AnthropicModel, "ANTHROPIC_API_KEY", {"content": [{"type": "text", "text": "ANSWER: 1"}], "usage": {"input_tokens": 5, "output_tokens": 2}}),
        (OpenAIModel, "OPENAI_API_KEY", {"choices": [{"message": {"content": "ANSWER: 1"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}),
        (GoogleModel, "GOOGLE_API_KEY", {"candidates": [{"content": {"parts": [{"text": "ANSWER: 1"}]}}], "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}}),
    ]
    for cls, env, payload in cases:
        monkeypatch.delenv(env, raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        m = cls("n", model="mid", transport=httpx.MockTransport(handler_for(payload)))
        with pytest.raises(MissingKeyError):
            asyncio.run(m.generate(req))
        monkeypatch.setenv(env, "SECRET-VALUE-123")
        out = asyncio.run(m.generate(req))
        assert out.text == "ANSWER: 1" and (out.input_tokens, out.output_tokens) == (5, 2) and not out.error
        assert "mid" in json.dumps(seen["body"]) or "mid" in seen["url"]
        assert "iVBOR" in json.dumps(seen["body"])  # base64 PNG present
        assert "SECRET-VALUE-123" in json.dumps(seen["headers"])  # sent as a header only...
        assert "SECRET-VALUE-123" not in m.cache_id and "SECRET-VALUE-123" not in json.dumps(out.to_dict())  # ...never stored
        assert m.cost(1_000_000, 0) is None
    m = OpenAIModel("n", price_in=2, price_out=4)
    assert m.cost(1_000_000, 500_000) == 4.0
    # http errors are flagged retryable appropriately
    for code, retry in ((429, True), (503, True), (400, False)):
        mm = OpenAIModel("n", transport=httpx.MockTransport(lambda r, c=code: httpx.Response(c, text="x")))
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        out = asyncio.run(mm.generate(req))
        assert out.error == f"http {code}" and out.meta["retryable"] is retry
    def boom(request): raise httpx.ConnectError("down")
    out = asyncio.run(OpenAIModel("n", transport=httpx.MockTransport(boom)).generate(req))
    assert out.error.startswith("transport") and out.meta["retryable"]
    monkeypatch.setenv("MY_KEY", "abc")
    assert OpenAIModel("n", api_key_env="MY_KEY")._key() == "abc"


def test_no_api_keys_in_source():
    import re
    pat = re.compile(r"(sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,})")
    for p in Path(__file__).parents[1].rglob("*"):
        if p.suffix in (".py", ".yaml", ".md", ".html", ".yml") and ".git" not in p.parts and "data" not in p.parts:
            assert not pat.search(p.read_text(errors="ignore")), p


# ------------------------------------------------------------------ analysis
def test_bootstrap_and_tables():
    recs = [{"base_id": i // 2, "correct": i % 4 != 0, "risk_weight": 1 + (i % 3), "strict": True, "outcome": "correct", "model": "m", "pack": "p"} for i in range(40)]
    ci = M.cluster_bootstrap(recs, lambda r: float(r["correct"]), None, 200, 0)
    assert ci["lo"] <= ci["mean"] <= ci["hi"] and ci["n"] == 40
    assert M.cluster_bootstrap([], lambda r: 1.0)["mean"] is None
    single = M.cluster_bootstrap(recs[:1], lambda r: 1.0)
    assert single["lo"] == single["hi"]
    assert M.cluster_bootstrap(recs, lambda r: float(r["correct"]), lambda r: r["risk_weight"], 0)["mean"] is not None
    t = M.acc_table(recs, ("model", "pack"), 50)
    assert t[0]["n"] == 40 and 0 <= t[0]["risk_weighted_acc"] <= 1


def test_rasch_orders_difficulty():
    import numpy as np
    rng = np.random.default_rng(0)
    b_true = np.linspace(-2, 2, 30)
    th = np.linspace(-2, 2, 24)
    p = 1 / (1 + np.exp(-(th[None, :] - b_true[:, None])))
    mat = (rng.random(p.shape) < p).astype(float)
    b, theta = M.rasch(mat)
    assert np.corrcoef(b, b_true)[0, 1] > 0.85 and theta[-1] > theta[0]


def test_full_analysis_outputs(dataset, small_cfg, tmp_path):
    root, tasks = dataset
    cfg = replace(small_cfg, cache_dir=str(tmp_path / "c"))
    res = tmp_path / "res"
    evaluate(cfg, root, res, tasks)
    out = tmp_path / "rep"
    r = analyze(cfg, root, res, out, tasks)
    for f in ("report.html", "metrics.json", "findings.md", "difficulty_tiers.json", "table_by_pack.csv"):
        assert (out / f).exists()
    html = (out / "report.html").read_text()
    for s in ("Findings", "What this means for deployment", "Explorer", "Failure gallery", "Synthetic mock models", "data:image/png;base64"):
        assert s in html
    assert "src=\"http" not in html and "<script src" not in html  # single self-contained file
    h = r["headline"]
    assert h["mock-oracle"]["plain"]["mean"] == 1.0 and h["mock-random"]["plain"]["mean"] < h["mock-noisy-strong"]["plain"]["mean"]
    assert r["abstention"]["mock-always-abstain"]["abstention_recall"] == 1.0 and r["abstention"]["mock-always-abstain"]["false_abstention_rate"] == 1.0
    assert r["abstention"]["mock-oracle"]["overconfidence_rate"] == 0.0
    assert r["pairs"]["mock-oracle"]["pair_accuracy"]["mean"] == 1.0 and r["pairs"]["mock-always-same"]["stuck_answer_rate"]["mean"] > 0.8
    sev = r["robustness"]["mock-noisy-strong"]
    k = next(iter(sev))
    assert sev[k][0]["severity"] == 0
    assert r["honest"] and all(0 <= v["mcnemar_exact_p"] <= 1 for v in r["honest"].values())
    assert r["controls"]["mock-oracle"]["none"]["acc"] == 0.0
    assert r["decomposition"]["mock-oracle"]["perception_failure_share"] is None
    assert r["repeats"] and r["errors"]["mock-random"]["n_wrong"] > 0 and r["findings"]
    assert calibration_models(cfg, ["mock-noisy-strong", "mock-oracle"]) == ["mock-noisy-strong"]
    assert sum(r["difficulty_tier_counts"].values()) > 0
    # triage runs on the response file
    tr = triage(res / "responses.jsonl", min_models=3)
    assert tr["n_tasks_considered"] > 0


def test_error_taxonomy_rules():
    base = {"correct": False, "outcome": "wrong", "parsed": 5, "truth": 4, "format_type": "integer"}
    assert M.classify_error({**base}) == "off_by_one"
    assert M.classify_error({**base, "parsed": 40}) == "scale_error"
    assert M.classify_error({**base, "parsed": 4.3, "truth": 4.0, "format_type": "numeric"}) == "near_miss_within_10pct"
    assert M.classify_error({**base, "parsed": 90, "truth": 4}) == "other_numeric_error"
    assert M.classify_error({**base, "parsed": True, "truth": False, "format_type": "boolean"}) == "boolean_flip"
    assert M.classify_error({**base, "parsed": "x", "truth": "y", "format_type": "categorical"}) == "wrong_label"
    assert M.classify_error({**base, "outcome": "overconfident"}) == "overconfident_on_missing_evidence"
    assert M.classify_error({**base, "outcome": "parse_fail"}) == "parse_failure"
    assert M.classify_error({**base, "outcome": "wrong_abstain"}) == "unnecessary_abstention"
    assert M.classify_error({**base, "correct": True}) == "correct"


# ------------------------------------------------------------------ CLI
def test_cli_end_to_end_mock(tmp_path, capsys):
    cfgp = tmp_path / "t.yaml"
    cfgp.write_text("name: tiny\nn_base_per_pack: 4\nperturb_subset: 1\nhonest_pair_target: 2\nrepeats: 3\nrepeat_subset: 2\nbootstrap_samples: 50\nmutation_trials: 4\n"
                    f"cache_dir: {tmp_path / 'cache'}\n")
    out = tmp_path / "out"
    assert cli_main(["all", "--mock", "--config", str(cfgp), "--out", str(out)]) == 0
    for f in ("tasks.jsonl", "reports/report.html", "reports/validation_report.md", "manifest.json", "results/responses.jsonl"):
        assert (out / f).exists(), f
    assert cli_main(["evaluate", "--mock", "--config", str(cfgp), "--out", str(out), "--dry-run", "--max-tasks", "5"]) == 0
    assert cli_main(["audit", "--config", str(cfgp), "--out", str(out), "--audit-dir", str(tmp_path / "aud"), "--n", "12"]) == 0
    assert (tmp_path / "aud" / "items.json").exists()
    assert cli_main(["verify", "--config", str(cfgp), "--out", str(out), "--audit-dir", str(tmp_path / "aud")]) == 0
    assert cli_main(["analyze", "--mock", "--config", str(cfgp), "--out", str(out)]) == 0
    assert cli_main(["perturb", "--config", str(cfgp), "--out", str(out)]) == 0
    assert cli_main(["evaluate", "--config", str(cfgp), "--out", str(out)]) == 2  # no models, no --mock
    assert cli_main(["generate", "--config", "nope.yaml"]) == 2
