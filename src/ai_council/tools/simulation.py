"""Monte Carlo scenario simulation and sensitivity analysis.

Every uncertain input is a three-point range (low, likely, high). Each scenario draws one
value per input from a PERT distribution, a smooth curve that peaks at the likely value
and stays inside the range (the usual choice for expert three-point estimates), and runs
the formula. Thousands of scenarios give the spread of outcomes and the chance of reaching
the threshold. A fixed seed makes every run reproducible: the same inputs always give the
same numbers. Plain Python only; no NumPy.

Sensitivity is a tornado analysis: move one input from its lowest to its highest value
while holding the others at their middle values, and see how far the outcome moves. The
input with the biggest swing is the one worth arguing about, or measuring.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Optional

from ..schemas import Distribution, Driver, Histogram
from .formula import Formula

SEED = 2026
SCENARIOS = 10_000
HISTOGRAM_BINS = 24

Range = tuple[float, float, float]  # low, likely, high


def pert(rng: random.Random, low: float, likely: float, high: float) -> float:
    if high <= low:
        return low
    a = 1 + 4 * (likely - low) / (high - low)
    b = 1 + 4 * (high - likely) / (high - low)
    return low + rng.betavariate(a, b) * (high - low)


def simulate(formula: Formula, ranges: dict[str, Range], *, scenarios: int = SCENARIOS, seed: int = SEED) -> list[float]:
    """Outcomes of ``scenarios`` random draws; failed arithmetic (e.g. x/0) is left out."""
    rng = random.Random(seed)
    names = sorted(ranges)
    outcomes = []
    for _ in range(scenarios):
        value = formula({n: pert(rng, *ranges[n]) for n in names})
        if not math.isnan(value):
            outcomes.append(value)
    return outcomes


def summarize(outcomes: list[float], threshold: float) -> Distribution:
    if not outcomes:
        return Distribution(chance_meets_threshold=0.0, p10=math.nan, p50=math.nan, p90=math.nan, mean=math.nan, scenarios=0)
    ordered = sorted(outcomes)
    return Distribution(
        chance_meets_threshold=sum(v >= threshold for v in ordered) / len(ordered),
        p10=quantile(ordered, 0.10),
        p50=quantile(ordered, 0.50),
        p90=quantile(ordered, 0.90),
        mean=statistics.fmean(ordered),
        scenarios=len(ordered),
    )


def quantile(ordered: list[float], q: float) -> float:
    """Linear interpolation between closest ranks; ``ordered`` must be sorted."""
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def histogram(outcomes: list[float], bins: int = HISTOGRAM_BINS) -> Histogram:
    """Counts over the 1st-99th percentile range; the extreme tails go into the end bins."""
    if not outcomes:
        return Histogram(edges=[], counts=[])
    ordered = sorted(outcomes)
    lo, hi = quantile(ordered, 0.01), quantile(ordered, 0.99)
    if hi <= lo:
        return Histogram(edges=[lo, lo], counts=[len(ordered)])
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in ordered:
        counts[min(bins - 1, max(0, int((v - lo) / width)))] += 1
    return Histogram(edges=[lo + i * width for i in range(bins + 1)], counts=counts)


def envelope(ranges_by_member: list[dict[str, Range]]) -> dict[str, Range]:
    """One range per input spanning the whole council: lowest low, median likely, highest high."""
    names = {n for r in ranges_by_member for n in r}
    result = {}
    for n in names:
        triples = [r[n] for r in ranges_by_member if n in r]
        result[n] = (min(t[0] for t in triples), statistics.median(t[1] for t in triples), max(t[2] for t in triples))
    return result


def tornado(formula: Formula, ranges: dict[str, Range], threshold: float) -> list[Driver]:
    """Inputs ranked by how far the outcome moves across each input's range."""
    middle = {n: r[1] for n, r in ranges.items()}
    drivers = []
    for name, (low, _likely, high) in ranges.items():
        at_low = formula({**middle, name: low})
        at_high = formula({**middle, name: high})
        if math.isnan(at_low) or math.isnan(at_high):
            continue
        drivers.append(
            Driver(
                variable=name,
                low=low,
                high=high,
                outcome_at_low=at_low,
                outcome_at_high=at_high,
                swing=abs(at_high - at_low),
                break_even=break_even(formula, middle, name, low, high, threshold),
            )
        )
    return sorted(drivers, key=lambda d: d.swing, reverse=True)


def break_even(
    formula: Formula, middle: dict[str, float], name: str, low: float, high: float, threshold: float
) -> Optional[float]:
    """Value of ``name`` (others at their middle) where the outcome crosses the threshold, by bisection."""

    def gap(x: float) -> float:
        return formula({**middle, name: x}) - threshold

    g_low, g_high = gap(low), gap(high)
    if math.isnan(g_low) or math.isnan(g_high) or g_low * g_high > 0 or g_low == g_high:
        return None
    a, b = low, high
    for _ in range(60):
        mid = (a + b) / 2
        g_mid = gap(mid)
        if math.isnan(g_mid):
            return None
        if (g_mid < 0) == (g_low < 0):
            a, g_low = mid, g_mid
        else:
            b = mid
    return (a + b) / 2
