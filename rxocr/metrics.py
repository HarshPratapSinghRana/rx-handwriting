"""Task metrics. All string comparisons use data.norm (case/space-insensitive)."""
from __future__ import annotations

from rapidfuzz.distance import Levenshtein

from .data import norm


def outcome(pred: str, truth: str, lex_set: set[str]) -> str:
    p, t = norm(pred), norm(truth)
    if p == t:
        return "correct"
    if p in lex_set:
        return "dangerous"      # a *different real medicine* - can reach a patient
    return "flagged"            # not a real name - a pharmacist will catch it


def cer(pred: str, truth: str) -> float:
    p, t = norm(pred).rstrip("?"), norm(truth)
    return Levenshtein.distance(p, t) / max(len(t), 1)


def summarize(preds: list[str], truths: list[str], lex_set: set[str], seen: list[bool] | None = None,
              lam: float = 5.0) -> dict:
    n = len(preds)
    outs = [outcome(p, t, lex_set) for p, t in zip(preds, truths)]
    c, d, f = (outs.count(k) for k in ("correct", "dangerous", "flagged"))
    res = {
        "n": n,
        "acc": c / n,
        "dangerous_rate": d / n,
        "flagged_rate": f / n,
        "cer": sum(cer(p, t) for p, t in zip(preds, truths)) / n,
        "coverage": (c + d) / n,                       # fraction where we committed to a real name
        "precision_when_committed": c / max(c + d, 1),
        f"utility_lam{lam:g}": (c - lam * d) / n,
    }
    if seen is not None:
        for flag, tag in ((True, "seen"), (False, "unseen")):
            idx = [i for i, s in enumerate(seen) if s == flag]
            if idx:
                res[f"acc_{tag}"] = sum(outs[i] == "correct" for i in idx) / len(idx)
                res[f"danger_{tag}"] = sum(outs[i] == "dangerous" for i in idx) / len(idx)
                res[f"n_{tag}"] = len(idx)
    return res
