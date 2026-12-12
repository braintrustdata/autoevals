import pytest

from autoevals import Score


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -0.01, 1.01])
def test_score_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="must be between 0 and 1"):
        Score(name="example", score=value)


@pytest.mark.parametrize("value", [None, 0.0, 0.5, 1.0])
def test_score_accepts_skipped_and_normalized_values(value):
    assert Score(name="example", score=value).as_dict()["score"] == value
