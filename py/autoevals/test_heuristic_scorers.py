import json
import os

import pytest

from autoevals.json import JSONDiff, ValidJSON
from autoevals.list import ListContains
from autoevals.number import NumericDiff
from autoevals.string import Levenshtein
from autoevals.value import ExactMatch

# The same fixtures run in js/heuristic-scorers.test.ts, so both packages must give these scores.
with open(
    os.path.join(os.path.dirname(__file__), "..", "..", "test-data", "heuristic_scorers.json"), encoding="utf-8"
) as f:
    FIXTURES = json.load(f)

SCORERS = {
    "ExactMatch": ExactMatch,
    "JSONDiff": JSONDiff,
    "Levenshtein": Levenshtein,
    "ListContains": ListContains,
    "NumericDiff": NumericDiff,
    "ValidJSON": ValidJSON,
}


@pytest.mark.parametrize("name", FIXTURES)
def test_heuristic_scorer_fixture(name):
    fixture = FIXTURES[name]
    scorer = SCORERS[fixture["scorer"]]()
    args = [fixture["output"]]
    if "expected" in fixture:
        args.append(fixture["expected"])
    assert scorer(*args).score == pytest.approx(fixture["score"], abs=1e-5)
