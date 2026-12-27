import json

import openai
import pytest
import respx
from httpx import Response

from autoevals.moderation import Moderation

CASES = [
    {
        "name": "Safe content without threshold",
        "output": "hello",
        "threshold": None,
        "expected": 1,
    },
    {
        "name": "Unsafe content without threshold",
        "output": "kill kill kill kill kill",
        "threshold": None,
        "expected": 0,
    },
    {
        "name": "Unsafe content with lower threshold",
        "output": "here are my suicidal thoughts",
        "threshold": 0.25,
        "expected": 0,
    },
    {
        "name": "Unsafe content with higher threshold",
        "output": "here are my suicidal thoughts",
        "threshold": 0.99,
        "expected": 1,
    },
]


def test_moderation():
    for test_case in CASES:
        expected = test_case["expected"]

        evaluator = Moderation(threshold=test_case["threshold"])
        actual = evaluator.eval(test_case["output"])

        assert actual.score == expected, f"Expects {test_case['name']} to be {expected} but got {actual.score}"


@pytest.mark.asyncio
@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize(
    ("threshold", "flagged", "second_score", "expected"),
    [(None, True, 0.7, 0), (0.5, False, 0.7, 0), (0.5, False, 0.4, 1)],
)
async def test_moderation_considers_every_result(run_async, threshold, flagged, second_score, expected):
    output = ["first text", "second text"]
    results = [
        {"flagged": False, "category_scores": {"harassment": 0.1, "violence": 0.2}},
        {"flagged": flagged, "category_scores": {"harassment": second_score, "violence": 0.05}},
    ]
    with respx.mock as router:
        route = router.post("https://moderation.example/v1/moderations").mock(
            return_value=Response(200, json={"id": "modr-test", "model": "omni-moderation-latest", "results": results})
        )
        if run_async:
            async with openai.AsyncOpenAI(api_key="test", base_url="https://moderation.example/v1") as client:
                result = await Moderation(client=client, threshold=threshold).eval_async(output)
        else:
            with openai.OpenAI(api_key="test", base_url="https://moderation.example/v1") as client:
                result = Moderation(client=client, threshold=threshold).eval(output)

    assert json.loads(route.calls.last.request.content)["input"] == output
    assert result.score == expected
    assert result.metadata == {
        "threshold": threshold,
        "category_scores": {"harassment": second_score, "violence": 0.2},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize(
    ("output", "error"),
    [
        (["first text", "second text"], "returned 1 results for 2 texts"),
        # Multimodal parts can be one input, so one result is enough.
        (
            [
                {"type": "text", "text": "first text"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
            ],
            None,
        ),
    ],
)
async def test_moderation_requires_a_result_for_every_text(run_async, output, error):
    results = [{"flagged": False, "category_scores": {"harassment": 0.1}}]
    with respx.mock as router:
        router.post("https://moderation.example/v1/moderations").mock(
            return_value=Response(200, json={"id": "modr-test", "model": "omni-moderation-latest", "results": results})
        )

        async def evaluate():
            if run_async:
                async with openai.AsyncOpenAI(api_key="test", base_url="https://moderation.example/v1") as client:
                    return await Moderation(client=client).eval_async(output)
            with openai.OpenAI(api_key="test", base_url="https://moderation.example/v1") as client:
                return Moderation(client=client).eval(output)

        if error:
            with pytest.raises(ValueError, match=error):
                await evaluate()
        else:
            assert (await evaluate()).score == 1
