"""Standalone baseline evaluation controls; never controls the policy's Base model."""

import os


def evaluate_base(method, explicit=None):
    if explicit is not None:
        if not isinstance(explicit, bool):
            raise ValueError("evaluate_base must be boolean")
        return explicit
    value = os.environ.get(f"{method.upper()}_EVAL_BASE", "0")
    if value not in ("0", "1"):
        raise ValueError(f"{method.upper()}_EVAL_BASE must be 0 or 1")
    return value == "1"


def percent_or_none(value):
    return None if value is None else 100 * value


def mean_if_complete(values):
    values = list(values)
    return sum(values) / len(values) if values and all(v is not None for v in values) else None
