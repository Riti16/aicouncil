"""How far to trust a number that came from a sample.

* A single rate (a survey: "40% of 50 people would pay") gets a 95% Wilson confidence
  interval, the margin of error, and the sample size needed for ±5 points.
* An A/B test (control rate and n, variant rate and n) gets the difference with a 95%
  confidence interval, a two-sided p-value from a two-proportion z-test, and the sample
  size per group needed to detect a difference that size with 80% power.

Standard textbook formulas in plain Python, so the results can be checked by hand.
"""

from __future__ import annotations

import math
from typing import Optional

from ..schemas import DataCheckResult, DataKind, DataPoint

Z95 = 1.959964  # two-sided 95%
Z80 = 0.841621  # one-sided 80% power
TARGET_MARGIN = 0.05


def as_fraction(rate: float) -> Optional[float]:
    """Rates should be fractions; accept percentages (e.g. 40 for 40%) as well."""
    if not math.isfinite(rate) or rate < 0:
        return None
    if rate > 1:
        return rate / 100 if rate <= 100 else None
    return rate


def wilson_interval(p: float, n: int, z: float = Z95) -> tuple[float, float]:
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def sample_size_for_margin(p: float, margin: float = TARGET_MARGIN, z: float = Z95) -> int:
    p = min(max(p, 0.01), 0.99)  # a rate of 0 or 1 would say "one person is enough"
    return math.ceil(z * z * p * (1 - p) / (margin * margin))


def two_proportion_test(pa: float, na: int, pb: float, nb: int) -> tuple[float, float, float, float]:
    """(difference B-A, CI low, CI high, two-sided p-value)."""
    diff = pb - pa
    se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    pooled = (pa * na + pb * nb) / (na + nb)
    se0 = math.sqrt(pooled * (1 - pooled) * (1 / na + 1 / nb))
    if se0 == 0:
        p_value = 1.0 if diff == 0 else 0.0
    else:
        p_value = math.erfc(abs(diff / se0) / math.sqrt(2))
    return diff, diff - Z95 * se, diff + Z95 * se, p_value


def sample_size_per_group(pa: float, pb: float) -> Optional[int]:
    """People per group to detect a difference of pb - pa at 5% significance with 80% power."""
    diff = abs(pb - pa)
    if diff == 0:
        return None
    mean = (pa + pb) / 2
    numerator = Z95 * math.sqrt(2 * mean * (1 - mean)) + Z80 * math.sqrt(pa * (1 - pa) + pb * (1 - pb))
    return math.ceil((numerator / diff) ** 2)


def check(point: DataPoint, fact_id: str) -> Optional[DataCheckResult]:
    """The check for one data point, or None if its numbers cannot be used."""
    pa = as_fraction(point.rate_a)
    if pa is None or point.n_a < 1:
        return None
    if point.kind == DataKind.PROPORTION:
        low, high = wilson_interval(pa, point.n_a)
        needed = sample_size_for_margin(pa)
        margin = (high - low) / 2
        enough = (
            "precise to within 5 points"
            if margin <= TARGET_MARGIN
            else f"about {needed:,} responses would be needed for ±5 points"
        )
        summary = (
            f"{point.label}: {pct(pa)} of {point.n_a:,}. The 95% confidence interval is {pct(low)} to "
            f"{pct(high)} (about ±{margin * 100:.0f} points); {enough}."
        )
        return DataCheckResult(
            label=point.label, kind=point.kind, rate_a=pa, n_a=point.n_a,
            ci_low=low, ci_high=high, n_needed=needed, summary=summary, fact_id=fact_id,
        )
    pb = as_fraction(point.rate_b)
    if pb is None or point.n_b < 1:
        return None
    diff, low, high, p_value = two_proportion_test(pa, point.n_a, pb, point.n_b)
    needed = sample_size_per_group(pa, pb)
    relative = f", {diff / pa * 100:+.0f}% relative" if pa > 0 else ""
    verdict = "statistically significant at the 5% level" if p_value < 0.05 else "not statistically significant at the 5% level"
    power = f" Detecting a difference this size reliably (80% power) needs about {needed:,} per group." if needed else ""
    summary = (
        f"{point.label}: B {pct(pb)} (n={point.n_b:,}) vs A {pct(pa)} (n={point.n_a:,}), a difference of "
        f"{diff * 100:+.2f} points{relative}. 95% confidence interval for the difference: {low * 100:+.2f} to "
        f"{high * 100:+.2f} points; p = {p_value:.3f}, {verdict}.{power}"
    )
    return DataCheckResult(
        label=point.label, kind=point.kind, rate_a=pa, n_a=point.n_a, rate_b=pb, n_b=point.n_b,
        ci_low=low, ci_high=high, p_value=p_value, n_needed=needed, summary=summary, fact_id=fact_id,
    )


def pct(x: float) -> str:
    value = x * 100
    return f"{value:.1f}%" if value < 10 else f"{value:.0f}%"
