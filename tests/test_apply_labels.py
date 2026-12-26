"""Human labels -> eval pairs: drafts never leak in as judgements."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from citefall.verifier_eval import labels_status, load_pairs

DIR = Path(__file__).resolve().parent.parent / "benchmark" / "verifier_eval"
_spec = importlib.util.spec_from_file_location("apply_labels", DIR / "apply_labels.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _p(i, label="SUPPORTED", **kw):
    return {"id": i, "span": "s", "sentence": "t", "label": label,
            "labeler": "draft:x", **kw}


def _a(**votes):
    return {k: {"v": v} for k, v in votes.items()}


def test_human_label_replaces_draft_and_unjudged_or_doubtful_are_dropped():
    pairs = [_p("a"), _p("b", "UNSUPPORTED", error_type="number"),
             _p("c", "UNSUPPORTED", error_type="scope"), _p("d"), _p("e")]
    out, rep = mod.apply(pairs, {"h": _a(a="U", b="U", c="S", d="D")})
    assert [(p["id"], p["label"], p.get("error_type")) for p in out] == [
        ("a", "UNSUPPORTED", "unspecified"), ("b", "UNSUPPORTED", "number"),
        ("c", "SUPPORTED", None)]
    assert labels_status(out) == "human"
    assert (rep["kept"], rep["doubtful"], rep["unjudged"]) == (3, 1, 1)
    assert rep["changed_from_draft"] == 2


def test_two_labelers_must_agree():
    pairs = [_p(i) for i in "abcd"]
    out, rep = mod.apply(pairs, {"h": _a(a="S", b="S", c="U", d="U"),
                                 "k": _a(a="S", b="U", c="U", d="U")})
    assert [p["id"] for p in out] == ["a", "c", "d"]
    assert rep["disagreement"] == 1 and rep["kappa"] == pytest.approx(0.5)


def test_missing_context_is_counted_apart_and_dropped():
    out, rep = mod.apply([_p("a"), _p("b")], {"h": _a(a="C", b="S")})
    assert [p["id"] for p in out] == ["b"]
    assert (rep["missing_context"], rep["doubtful"]) == (1, 0)


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="unknown"):
        mod.apply([_p("a")], {"h": _a(z="S")})
    with pytest.raises(ValueError, match="verdict"):
        mod.apply([_p("a")], {"h": _a(a="X")})


def test_shipped_candidates_quote_their_source_verbatim():
    root = DIR.parent.parent
    pairs = load_pairs(DIR / "candidates_it.jsonl")
    assert len(pairs) + len(load_pairs(DIR / "pairs.jsonl")) >= 200
    for p in pairs:
        text = (root / p["source"]).read_text(encoding="utf-8")
        assert p["span"] in p["context"] and p["context"] in text, p["id"]
