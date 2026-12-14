"""Evaluation against binary greenwashing labels (EmeraldData, GreenClaims).

Label mapping (design doc, Data section):
    Supported                -> not_greenwashing
    Contradicted, Weightless -> greenwashing
    Unverifiable             -> abstain (lowers coverage, not accuracy)

Results are reported two ways: on covered items only, and on all items with
abstentions counted as errors, so a system cannot look good by abstaining.
"""

from __future__ import annotations

from typing import Optional

from .schema import Label

GW, NGW = "greenwashing", "not_greenwashing"
CLASSES = (GW, NGW)


def to_binary(label: Label) -> Optional[str]:
    if label == Label.SUPPORTED:
        return NGW
    if label in (Label.CONTRADICTED, Label.WEIGHTLESS):
        return GW
    return None


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def binary_metrics(gold: list[str], pred: list[Optional[str]]) -> dict:
    assert len(gold) == len(pred)
    n = len(gold)
    covered = [(g, p) for g, p in zip(gold, pred) if p is not None]
    per_class = {}
    for c in CLASSES:
        tp = sum(1 for g, p in covered if g == c and p == c)
        fp = sum(1 for g, p in covered if g != c and p == c)
        fn = sum(1 for g, p in covered if g == c and p != c)
        per_class[c] = {**_prf(tp, fp, fn), "support": sum(1 for g in gold if g == c)}
    correct = sum(1 for g, p in covered if g == p)
    confusion = {g: {p: 0 for p in (*CLASSES, "abstain")} for g in CLASSES}
    for g, p in zip(gold, pred):
        if g in confusion:
            confusion[g][p or "abstain"] += 1
    return {
        "n": n,
        "coverage": round(len(covered) / n, 4) if n else 0.0,
        "accuracy_covered": round(correct / len(covered), 4) if covered else 0.0,
        "accuracy_all": round(correct / n, 4) if n else 0.0,
        "macro_f1_covered": round(sum(per_class[c]["f1"] for c in CLASSES) / len(CLASSES), 4),
        "per_class_covered": per_class,
        "confusion": confusion,
    }


def reason_type_table(rows: list[tuple[Optional[int], list[str]]]) -> dict[str, dict[str, int]]:
    """Cross-tabulate silver greenwashing types against fired reason codes.
    Use it to propose (and then hand-check) a Type -> R-code mapping."""
    table: dict[str, dict[str, int]] = {}
    for silver, codes in rows:
        key = f"Type {silver}" if silver is not None else "none"
        bucket = table.setdefault(key, {})
        for code in codes or ["-"]:
            bucket[code] = bucket.get(code, 0) + 1
    return table
