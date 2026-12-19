"""Audit matching, query isolation and neighborhood rules on synthetic scores."""

from itertools import permutations, product
from random import Random

import pytest

from research.grand_ppo.v5_joint_search import BUDGET, METHODS, _choose, trace


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("first", (0, 1))
def test_exact_query_budget_and_incumbent_changes(method, first):
    assert BUDGET == 7
    for start in product(range(6), repeat=2):
        calls = []

        def score(pair, calls=calls):
            assert pair not in calls and len(calls) < BUDGET
            assert all(0 <= c < 6 for c in pair)
            if calls:
                changed = tuple(i for i in (0, 1) if pair[i] != calls[-1][i])
                if method == "coordinate":
                    assert changed == ((first + len(calls) - 1) % 2,)
                elif method == "joint":
                    assert changed == (0, 1)
            calls.append(pair)
            return (0, len(calls))  # Each plan is a strict improvement.

        result = trace(method, start, 23, first, score)
        assert result == calls and len(result) == BUDGET and result[0] == start


def test_matched_permutations_and_stable_ties():
    # Every challenger ties the initial plan. The eligibility mask must
    # remain centered at that initial plan in all six proposal rounds.
    start = (3, 4)
    for seed in (0, 1, 1001, 99999):
        rng = Random(seed)
        orders = []
        for _ in range(BUDGET - 1):
            order = list(product(range(6), repeat=2))
            rng.shuffle(order)
            orders.append(order)
        for method in METHODS:
            for first in (0, 1):
                expected = [start]
                for step, order in enumerate(orders):
                    a = (first + step) % 2
                    for p in order:
                        if p in expected:
                            continue
                        if method == "coordinate" and p[1 - a] != start[1 - a]:
                            continue
                        if method == "joint" and (p[0] == start[0] or p[1] == start[1]):
                            continue
                        expected.append(p)
                        break
                assert trace(method, start, seed, first, lambda p: (1, -2)) == expected


def test_uniform_restriction_and_fallback_exhaustively():
    # Exactly half of the permutations favor each eligible row, even
    # with extraneous ineligible plans ahead of it.
    plans = [(3, 0), (5, 0), (0, 1), (3, 2)]
    chosen = [_choose("coordinate", (0, 0), 0, list(p)) for p in permutations(plans)]
    assert chosen.count((3, 0)) == chosen.count((5, 0)) == 12
    assert _choose("coordinate", (0, 0), 0, [(1, 1), (0, 2)]) == (0, 2)
    with pytest.raises(RuntimeError, match="exhausted"):
        _choose("coordinate", (0, 0), 0, [(1, 1)])


@pytest.mark.parametrize("method", METHODS)
def test_first_score_component_has_priority_and_no_retry_after_failure(method):
    calls = []

    def limited(pair):
        calls.append(pair)
        if len(calls) == 4:
            raise LookupError("no more evaluations")
        return (int(len(calls) == 1), len(calls))

    with pytest.raises(LookupError, match="no more evaluations"):
        trace(method, (0, 0), 10, 1, limited)
    assert calls == trace(method, (0, 0), 10, 1, lambda p: (0,))[:4]


@pytest.mark.parametrize(
    "bad",
    [
        {"method": "unknown"},
        {"first": True},
        {"first": 2},
        {"start": (0, -1)},
        {"start": (6, 2)},
        {"start": (1.0, 0)},
        {"start": (0,)},
        {"seed": 1.5},
    ],
)
def test_invalid_configuration_does_not_spend_queries(bad):
    config = {"method": "coordinate", "start": (2, 2), "seed": 3, "first": 0, **bad}
    with pytest.raises(ValueError):
        trace(**config, score=lambda p: pytest.fail("queried before validation"))


@pytest.mark.parametrize("bad", [(), 1, (1, 2), (None,), (float("nan"),), (float("inf"),)])
def test_bad_score_stops_before_third_query(bad):
    values = iter([(0,), bad])
    with pytest.raises(ValueError, match="Scores"):
        trace("joint", (0, 0), 2, 0, lambda p: next(values))
