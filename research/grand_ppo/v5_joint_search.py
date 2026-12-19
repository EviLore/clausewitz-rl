"""Matched seven-query searches over the Waterloo continuation grid."""

from collections.abc import Callable
from itertools import product
from math import isfinite
from numbers import Integral, Real
from random import Random

METHODS = ("coordinate", "joint", "random")
BUDGET = 7
_GRID = tuple(product(range(6), repeat=2))
Plan = tuple[int, int]


def _choose(method: str, incumbent: Plan, axis: int, remaining: list[Plan]) -> Plan:
    """Take the first eligible plan in a shared, randomly ordered list."""
    if method == "random":
        return remaining[0]
    if method == "joint":
        return next(p for p in remaining if p[0] != incumbent[0] and p[1] != incumbent[1])
    # The incumbent is already excluded. Holding the other coordinate
    # constant therefore changes exactly one coordinate.
    for fixed in (1 - axis, axis):
        for p in remaining:
            if p[fixed] == incumbent[fixed]:
                return p
    raise RuntimeError("Both coordinate neighborhoods are exhausted")


def _integer(x) -> bool:
    return isinstance(x, Integral) and not isinstance(x, bool)


def trace(
    method: str,
    start: Plan,
    seed: int,
    first: int,
    score: Callable[[Plan], tuple],
) -> list[Plan]:
    """Query one plan at a time, keeping the earliest best score as incumbent.

    Coordinate search prefers axis `first` on the first proposal. Every method
    uses an identical permutation of all 36 plans at each proposal for a given
    seed. Filtering that permutation gives a uniform draw among eligible plans
    without changing the random stream for later proposals.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown search method {method!r}")
    if (
        not isinstance(start, tuple)
        or len(start) != 2
        or not all(_integer(x) and 0 <= x < 6 for x in start)
    ):
        raise ValueError("Expected a (farm, defense) start in the 6 by 6 grid")
    if not _integer(first) or first not in (0, 1):
        raise ValueError("First coordinate must be 0 or 1")
    if not _integer(seed):
        raise ValueError("Search seed must be an integer")

    rng = Random(int(seed))
    queried: list[Plan] = []
    incumbent = candidate = (int(start[0]), int(start[1]))
    best = None
    for step in range(BUDGET):
        if step:
            order = list(_GRID)
            rng.shuffle(order)
            remaining = [p for p in order if p not in queried]
            candidate = _choose(method, incumbent, (first + step - 1) % 2, remaining)
        value = score(candidate)
        if (
            not isinstance(value, tuple)
            or not value
            or (best is not None and len(value) != len(best))
            or any(not isinstance(x, Real) or not isfinite(x) for x in value)
        ):
            raise ValueError("Scores must be nonempty, fixed-length tuples of finite numbers")
        queried.append(candidate)
        if best is None or value > best:
            incumbent, best = candidate, value
    return queried
