"""Temperature scaling of saved option probabilities (no model or GPU required)."""
import math
import json
from collections.abc import Mapping
from pathlib import Path

from .metrics import NLL_MIN_PROB, compute_metrics

# A bounded optimum is reported at the boundary, rather than returning 0 or inf.
MIN_TEMPERATURE = 1e-3
MAX_TEMPERATURE = 1e3


def load_calibration(path):
    """Load the shared #23 schema; reject invalid values before scoring."""
    result = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Calibration must be a JSON object")
    for field in ("temperature", "raw_threshold", "scaled_threshold"):
        value = result.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Calibration {field} must be a finite number")
        if (value <= 0 if field == "temperature" else not 0 <= value <= 1):
            raise ValueError(f"Invalid calibration {field}: {value}")
    return result


def _validated_rows(probabilities, answers=None):
    rows = list(probabilities)
    if answers is None:
        answers = [max(sorted(p), key=p.get) if p else None for p in rows]
    else:
        answers = list(answers)
    compute_metrics(rows, answers)
    return rows, answers


def _log_rows(probabilities):
    return [{k: math.log(max(p, NLL_MIN_PROB)) for k, p in row.items()}
            for row in probabilities]


def _scaled_row(logs, inverse_temperature):
    # Subtract before multiplying: stable even for a very small temperature.
    top = max(logs.values())
    weights = {k: math.exp((v - top) * inverse_temperature) for k, v in logs.items()}
    total = math.fsum(weights.values())
    return {k: w / total for k, w in weights.items()}


def apply_temperature(probabilities, T):
    """Return softmax(log(max(p, NLL_MIN_PROB)) / T).

    Accept one letter-probability dict or a sequence of such dicts; return the
    corresponding dict or list. Raw inputs are never mutated. Use the raw
    prediction as the answer label; scaling supplies confidence only.
    """
    if isinstance(T, bool) or not math.isfinite(T) or T <= 0:
        raise ValueError("Temperature must be finite and positive")
    single = isinstance(probabilities, Mapping)
    rows, _ = _validated_rows([probabilities] if single else probabilities)
    scaled = [_scaled_row(row, 1 / T) for row in _log_rows(rows)]
    return scaled[0] if single else scaled


def fit_temperature(probabilities, answers):
    """Minimize mean NLL on calib, with T in [1e-3, 1e3].

    NLL is convex in inverse temperature beta = 1/T. Bisect its monotone
    derivative on a logarithmic beta scale. This avoids an optimizer dependency
    and handles saturated models whose finite optimum is at a boundary.
    For distributions with no temperature information, return 1.
    """
    rows, answers = _validated_rows(probabilities, answers)
    logs = _log_rows(rows)
    if all(max(row.values()) - min(row.values()) < 1e-14 for row in logs):
        return 1.0

    def derivative(beta):
        terms = []
        for row, answer in zip(logs, answers):
            scaled = _scaled_row(row, beta)
            terms.append(math.fsum(scaled[k] * v for k, v in row.items()) - row[answer])
        return math.fsum(terms) / len(terms)

    low, high = -math.log(MAX_TEMPERATURE), -math.log(MIN_TEMPERATURE)
    if derivative(math.exp(low)) >= 0:
        return MAX_TEMPERATURE
    if derivative(math.exp(high)) <= 0:
        return MIN_TEMPERATURE
    for _ in range(60):
        middle = (low + high) / 2
        if derivative(math.exp(middle)) > 0:
            high = middle
        else:
            low = middle
    return math.exp(-(low + high) / 2)


def coverage_threshold(confidences, coverage=0.8):
    """Smallest top-k cutoff attaining at least the requested coverage.

    Answer when confidence >= cutoff. Equal confidences are all accepted, so
    achieved coverage can exceed the target. Non-integer coverage*n rounds up.
    """
    values = list(confidences)
    if not values or any(not math.isfinite(c) or not 0 <= c <= 1 for c in values):
        raise ValueError("Require nonempty finite confidences in [0, 1]")
    if isinstance(coverage, bool) or not math.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError("Coverage must be in (0, 1]")
    count = coverage * len(values)
    if math.isclose(count, round(count), abs_tol=1e-12, rel_tol=0):
        count = round(count)
    k = max(1, math.ceil(count))
    return sorted(values, reverse=True)[k - 1]
