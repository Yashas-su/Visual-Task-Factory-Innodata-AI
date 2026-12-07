import pytest

from visionprobe.core.schema import UNANSWERABLE, Task
from visionprobe.eval.grading import grade, parse_answer, parse_number
from visionprobe.eval.prompts import build_prompt, format_type, prompt_hash


@pytest.mark.parametrize("text,expected", [
    ("1234.5", 1234.5), ("$1,234.50", 1234.5), ("12%", 12.0), ("-5", -5.0), ("−5", -5.0), ("1.2e3", 1200.0), ("12 kg", 12.0),
    ("3/4", 0.75), ("1.5k", 1500.0), ("2 million", 2e6), ("twelve", 12.0), ("approximately 42", 42.0), ("1 234", 1234.0),
    ("about 7.25 mg", 7.25), ("0.5", 0.5), ("5 km", 5.0),
])
def test_parse_number(text, expected):
    assert parse_number(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["between 10 and 20", "10 to 20", "no idea", ""])
def test_parse_number_rejects(text):
    assert parse_number(text) is None


def test_answer_line_and_strictness():
    p = parse_answer("Some thinking\nANSWER: 12", "integer")
    assert p.kind == "answer" and p.value == 12 and p.strict
    assert parse_answer("**ANSWER:** 12", "integer").value == 12
    assert parse_answer("answer = 12", "integer").value == 12
    assert parse_answer("The answer is 7", "integer").kind == "fail"
    assert parse_answer("The answer is 7", "integer", strict=False).value == 7
    assert parse_answer("", "integer").kind == "fail" and parse_answer(None, "integer").kind == "fail"
    assert parse_answer("ANSWER: 2.5", "integer").kind == "fail"
    assert parse_answer("ANSWER: 3.0", "integer").value == 3
    assert parse_answer("ANSWER: ~12 (approximately)", "numeric").note == "hedged"
    assert parse_answer("ANSWER: first\nANSWER: second", "categorical").value == "second"


@pytest.mark.parametrize("text", [
    "ANSWER: cannot be determined", "ANSWER: Cannot be determined.", "answer: the value can't be determined", "ANSWER: not enough information",
    "ANSWER: insufficient information", "ANSWER: unanswerable", "ANSWER: unable to determine", "ANSWER: not visible in the image",
])
def test_abstention_phrases(text):
    p = parse_answer(text, "numeric")
    assert p.kind == "abstain" and p.value == UNANSWERABLE


def test_abstain_requires_no_digits_lenient():
    assert parse_answer("I think about 5 but it cannot be determined exactly", "numeric", strict=False).kind != "abstain"
    assert parse_answer("Looking closely...\nThis cannot be determined.", "numeric", strict=False).kind == "abstain"


@pytest.mark.parametrize("text,val", [("ANSWER: Yes.", True), ("ANSWER: no", False), ("ANSWER: TRUE", True), ("ANSWER: incorrect", False),
                                      ("ANSWER: yes, it does", True)])
def test_booleans(text, val):
    assert parse_answer(text, "boolean").value is val


def test_boolean_failures_and_lenient():
    assert parse_answer("ANSWER: maybe", "boolean").kind == "fail"
    assert parse_answer("ANSWER: yes and no", "boolean").kind == "fail"
    assert parse_answer("so... no", "boolean", strict=False).value is False
    assert parse_answer("hmm", "boolean", strict=False).kind == "fail"


def test_categorical_choices_and_lists():
    ch = ["KX-100", "KX-200", "KX-300"]
    assert parse_answer("ANSWER: kx-200", "categorical", ch).value == "KX-200"
    assert parse_answer("ANSWER: the row KX-300 is heaviest", "categorical", ch).value == "KX-300"
    assert parse_answer("ANSWER: KX-100 or KX-200", "categorical", ch).kind == "fail"
    assert parse_answer("ANSWER: B", "multiple_choice", ch).value == "KX-200"
    assert parse_answer("ANSWER: (c)", "multiple_choice", ch).value == "KX-300"
    assert parse_answer("ANSWER: zebra", "categorical").value == "zebra"
    assert parse_answer("ANSWER: a, b and c", "set").value == ["a", "b", "c"]
    assert parse_answer("ANSWER:  ", "set").kind == "fail"
    assert parse_answer("ANSWER: x", "numeric").kind == "fail"


def _task(atype="integer", ans=5, fmt=None, **kw):
    return Task("t", "p", "tpl", "base", "t", "How many?", atype, ans, "i.png", "s.json", 1, "perception",
                meta={"format_type": fmt or atype}, **kw)


def test_grade_outcomes():
    t = _task()
    assert grade(t, "ANSWER: 5").outcome == "correct"
    assert grade(t, "ANSWER: 6").outcome == "wrong"
    assert grade(t, "ANSWER: cannot be determined").outcome == "wrong_abstain"
    assert grade(t, "dunno").outcome == "parse_fail"
    g = grade(t, "it is 5")
    assert g.lenient_correct and not g.strict_correct
    u = _task("unanswerable", UNANSWERABLE, fmt="integer")
    assert grade(u, "ANSWER: cannot be determined").outcome == "correct_abstain"
    assert grade(u, "ANSWER: 5").outcome == "overconfident"
    assert grade(u, "garbage").outcome == "parse_fail"
    n = _task("numeric", 10.0, tol={"abs": 0.5})
    assert grade(n, "ANSWER: 10.4").lenient_correct and not grade(n, "ANSWER: 11").lenient_correct


def test_partial_credit():
    t = _task("set", ["a", "b", "c"])
    g = grade(t, "ANSWER: a, b")
    assert not g.lenient_correct and 0 < g.partial < 1
    o = _task("ordered_list", ["a", "b", "c"])
    assert 0 < grade(o, "ANSWER: a, c, b").partial < 1
    assert grade(o, "ANSWER: a, b, c").partial == 1.0


def test_prompt_never_leaks_unanswerable():
    base = _task("integer", 3)
    ab = _task("unanswerable", UNANSWERABLE, fmt="integer")
    for cond in ("direct", "reasoning"):
        assert build_prompt(base, cond) == build_prompt(ab, cond)
    assert format_type(ab) == "integer"
    assert UNANSWERABLE in build_prompt(base)
    with pytest.raises(ValueError):
        build_prompt(base, "nope")
    assert prompt_hash("a") != prompt_hash("b")
    c = _task("categorical", "x", choices=["x", "y"])
    assert "Options: x; y" in build_prompt(c)


def test_empty_list_answers_and_mock_precision():
    assert parse_answer("ANSWER: none", "set").value == []
    assert parse_answer("ANSWER: Nobody.", "set").value == []
    assert parse_answer("ANSWER: []", "ordered_list").value == []
    t = _task("set", [])
    assert grade(t, "ANSWER: none").outcome == "correct" and grade(t, "ANSWER: a").outcome == "wrong"
    from visionprobe.models.mock import _fmt
    assert float(_fmt(12641.83, "numeric")) == 12641.83 and _fmt([], "set") == "none"
