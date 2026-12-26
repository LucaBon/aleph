"""Turn human judgements into a labeled pair set for ``citefall.verifier_eval``.

    python benchmark/verifier_eval/apply_labels.py \\
        --pairs benchmark/verifier_eval/pairs.jsonl benchmark/verifier_eval/candidates_it.jsonl \\
        --labels luca=labels_luca.json [other=labels_other.json] --out human_pairs.jsonl

A labels file is ``{"answers": {"<pair id>": {"v": "S" | "U" | "C" | "D"}}}``:
supported, unsupported, missing context (nothing shown contradicts the
sentence, but it presupposes something not shown), doubtful. The draft label is never used as a
judgement. A pair is kept only if every labeler judged it, none said missing
context or doubtful, and all agree; everything else is counted and dropped. ``error_type`` is the
draft's when the human also said UNSUPPORTED, else ``unspecified``.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from citefall.verifier import SUPPORTED, UNSUPPORTED
from citefall.verifier_eval import load_pairs

VERDICT = {"S": SUPPORTED, "U": UNSUPPORTED}


def kappa(a: list[str], b: list[str]):
    """Cohen's kappa; None when undefined (no items, or chance agreement is 1)."""
    n = len(a)
    if not n:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    chance = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return None if chance == 1 else (observed - chance) / (1 - chance)


def apply(pairs: list[dict], labels: dict[str, dict]) -> tuple[list[dict], dict]:
    if not labels:
        raise ValueError("no labels given")
    ids = {p["id"] for p in pairs}
    for who, answers in labels.items():
        if unknown := sorted(set(answers) - ids):
            raise ValueError(f"{who}: unknown pair ids {unknown[:5]}")
        if bad := sorted(i for i, a in answers.items() if a.get("v") not in ("S", "U", "C", "D")):
            raise ValueError(f"{who}: bad verdict for {bad[:5]}")
    out, n = [], Counter(kept=0, unjudged=0, missing_context=0, doubtful=0, disagreement=0)
    for p in pairs:
        votes = [a[p["id"]]["v"] if p["id"] in a else None for a in labels.values()]
        if None in votes:
            n["unjudged"] += 1
        elif "C" in votes:
            n["missing_context"] += 1
        elif "D" in votes:
            n["doubtful"] += 1
        elif len(set(votes)) > 1:
            n["disagreement"] += 1
        else:
            n["kept"] += 1
            q = {k: v for k, v in p.items() if k != "error_type"}
            q["label"] = VERDICT[votes[0]]
            q["labeler"] = "human:" + "+".join(labels)
            if q["label"] == UNSUPPORTED:
                q["error_type"] = p.get("error_type") or "unspecified"
            out.append(q)
    report = {"labelers": list(labels), **n,
              "changed_from_draft": sum(q["label"] != p["label"] for q in out
                                        for p in pairs if p["id"] == q["id"])}
    if len(labels) == 2:
        a, b = labels.values()
        both = [i for i in a if i in b and {a[i]["v"], b[i]["v"]} <= set(VERDICT)]
        report["kappa"] = kappa([a[i]["v"] for i in both], [b[i]["v"] for i in both])
    return out, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True, metavar="WHO=FILE")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    pairs = [p for f in args.pairs for p in load_pairs(f)]
    if len({p["id"] for p in pairs}) != len(pairs):
        raise SystemExit("duplicate pair ids across --pairs files")
    labels = {}
    for item in args.labels:
        who, sep, path = item.partition("=")
        if not (who and sep and path) or who in labels:
            raise SystemExit(f"--labels needs distinct WHO=FILE entries, got {item!r}")
        labels[who] = json.loads(Path(path).read_text(encoding="utf-8"))["answers"]
    out, report = apply(pairs, labels)
    Path(args.out).write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in out), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
