"""Domain-independent input classes for probe selection. No compatibility guarantee."""
from decimal import Decimal
import re

_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _number(x):
    if not x.is_finite():
        raise ValueError("Expected a finite JSON number")
    sign = "zero" if x == 0 else ("negative" if x < 0 else "positive")
    return sign, "integral" if x == x.to_integral_value() else "fractional"


def signature(x):
    """Return a hashable structural signature without learning from outputs."""
    if x is None:
        return ("null",)
    if type(x) is bool:
        return ("bool", x)
    if type(x) in (int, float):
        return ("number", *_number(Decimal(str(x))))
    if isinstance(x, str):
        if not x:
            return ("empty",)
        if x.isspace():
            return ("space",)
        if _NUMBER.fullmatch(x):
            return ("number-string", *_number(Decimal(x)))
        return ("text", x.isascii(), x != x.strip(), any(c.isdigit() for c in x),
                any(c.isalpha() for c in x), any(not c.isalnum() for c in x))
    if isinstance(x, dict):
        return ("object", tuple((k, signature(v)) for k, v in sorted(x.items())))
    if isinstance(x, list):
        return ("array", min(2, len(x)), frozenset(map(signature, x)))
    raise TypeError("Only JSON inputs are supported")


def boundary_plan(query, inputs, ranked_indices, cap):
    """Keep nearby probes in the same class or require full replay if uncovered.

    The host supplies the distance ordering. The second return value marks the
    fallback so a host can measure its cost separately.
    """
    if type(cap) is not int or cap <= 0 or not inputs:
        raise ValueError("A positive probe cap and a nonempty bank are required")
    order = list(ranked_indices)
    if any(type(i) is not int for i in order) or sorted(order) != list(range(len(inputs))):
        raise ValueError("The ordering must cover the entire bank once")
    target = signature(query)
    covered = [i for i in order if signature(inputs[i]) == target]
    return (covered[:cap], False) if covered else (order, True)
