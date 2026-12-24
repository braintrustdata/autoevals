import asyncio
import json

import pytest
import respx
from httpx import Response
from openai import AsyncOpenAI, OpenAI

from autoevals.ragas import AnswerSimilarity
from autoevals.string import EmbeddingSimilarity


@respx.mock
@pytest.mark.parametrize("is_async", [False, True])
def test_answer_similarity_honors_per_call_embedding_model(is_async, monkeypatch):
    monkeypatch.setattr(EmbeddingSimilarity, "_CACHE", {})
    models = []

    def reply(request):
        model = json.loads(request.content)["model"]
        models.append(model)
        return Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "embedding": [1.0, 0.0], "index": 0}],
                "model": model,
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    respx.post("https://answer-similarity.test/v1/embeddings").mock(side_effect=reply)
    client_options = {"api_key": "test", "base_url": "https://answer-similarity.test/v1"}
    values = {"output": "answer", "expected": "reference"}
    model = "text-embedding-3-small"
    override = "text-embedding-3-large"

    if is_async:

        async def evaluate():
            async with AsyncOpenAI(**client_options) as client:
                metric = AnswerSimilarity(model=model, client=client)
                first = await metric.eval_async(**values, embedding_model=override)
                second = await metric.eval_async(**values)
                return first, second

        first, second = asyncio.run(evaluate())
    else:
        with OpenAI(**client_options) as client:
            metric = AnswerSimilarity(model=model, client=client)
            first = metric.eval(**values, embedding_model=override)
            second = metric.eval(**values)

    assert first.score == second.score == 1
    assert models == [override, override, model, model]
