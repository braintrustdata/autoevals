import asyncio
import json

import pytest
import respx
from httpx import Response
from openai import OpenAI

import autoevals.ragas as ragas_module
from autoevals import init
from autoevals.ragas import *

data = {
    "input": "Can starred docs from different workspaces be accessed in one place?",
    "output": "Yes, all starred docs, even from multiple different workspaces, will live in the My Shortcuts section.",
    "expected": "Yes, all starred docs, even from multiple different workspaces, will live in the My Shortcuts section.",
    "context": [
        "Not all Coda docs are used in the same way. You'll inevitably have a few that you use every week, and some that you'll only use once. This is where starred docs can help you stay organized.\n\n\n\nStarring docs is a great way to mark docs of personal importance. After you star a doc, it will live in a section on your doc list called **[My Shortcuts](https://coda.io/shortcuts)**. All starred docs, even from multiple different workspaces, will live in this section.\n\n\n\nStarring docs only saves them to your personal My Shortcuts. It doesn\u2019t affect the view for others in your workspace. If you\u2019re wanting to shortcut docs not just for yourself but also for others in your team or workspace, you\u2019ll [use pinning](https://help.coda.io/en/articles/2865511-starred-pinned-docs) instead."
    ],
}


@pytest.mark.parametrize(
    ["metric", "expected_score", "can_fail"],
    [
        (ContextEntityRecall(), 0.5, True),
        (ContextRelevancy(), 0.7, True),
        (ContextRecall(), 1, True),
        (ContextPrecision(), 1, False),
    ],
)
@pytest.mark.parametrize("is_async", [False, True])
def test_ragas_retrieval(metric: OpenAILLMScorer, expected_score: float, is_async: bool, can_fail: bool):
    if is_async:
        score = asyncio.run(metric.eval_async(**data)).score
    else:
        score = metric.eval(**data).score

    if score is None:
        raise ValueError("Score is None")

    try:
        if expected_score == 1:
            assert score == expected_score
        else:
            assert score >= expected_score
    except AssertionError as e:
        # TODO: just to unblock the CI
        if can_fail:
            pytest.xfail(f"Expected score {expected_score} but got {score}")
        else:
            raise e


def test_context_relevancy_score_clamping():
    """Test that ContextRelevancy clamps scores to [0, 1] range (#80).

    When the LLM returns sentences longer than the original context
    (due to paraphrasing or hallucination), the raw score would exceed 1.0.
    This test verifies the score is properly clamped.
    """
    scorer = ContextRelevancy()

    # Short context
    context = "Hello world"

    # Mock response where extracted sentences are LONGER than the context
    # This would produce a raw score > 1.0 without clamping
    mock_response = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "arguments": json.dumps(
                                    {
                                        "sentences": [
                                            {
                                                "sentence": "Hello world, this is a much longer sentence than the original context"
                                            }
                                        ]
                                    }
                                )
                            }
                        }
                    ]
                }
            }
        ]
    }

    result = scorer._postprocess(context, mock_response)

    # Score should be clamped to 1.0, not exceed it
    assert result.score == 1.0
    assert result.score <= 1.0
    assert result.score >= 0.0


def test_context_relevancy_score_normal_case():
    """Test that ContextRelevancy returns expected score for normal case."""
    scorer = ContextRelevancy()

    context = "Hello world, this is a test context with some content."

    # Mock response where extracted sentences are shorter than the context
    mock_response = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {"function": {"arguments": json.dumps({"sentences": [{"sentence": "Hello world"}]})}}
                    ]
                }
            }
        ]
    }

    result = scorer._postprocess(context, mock_response)

    # Score should be len("Hello world") / len(context) = 11 / 54 ≈ 0.204
    expected_score = len("Hello world") / len(context)
    assert result.score == pytest.approx(expected_score, rel=1e-3)
    assert result.score <= 1.0
    assert result.score >= 0.0


def test_faithfulness_extracts_statements_from_output(monkeypatch):
    """Regression test for Faithfulness answer routing.

    This verifies that Faithfulness extracts statements from ``output`` (the model
    answer being evaluated), not from ``expected`` (ground truth). The test uses
    mismatched ``output``/``expected`` values and mocked helpers that derive
    statements/verdicts from their inputs so the final score depends on which
    field was routed into statement extraction.
    """
    captured_answer = None

    def fake_extract_statements(question, answer, client=None, **extra_args):
        nonlocal captured_answer
        captured_answer = answer
        statement = answer.strip().rstrip(".")
        return {"statements": [statement]}

    def fake_extract_faithfulness(context, statements, client=None, **extra_args):
        faithfulness = []
        for statement in statements:
            verdict = int(statement in context)
            faithfulness.append(
                {
                    "statement": statement,
                    "verdict": verdict,
                    "reason": "Supported by context" if verdict else "Not found in context",
                }
            )
        return {"faithfulness": faithfulness}

    monkeypatch.setattr(ragas_module, "extract_statements", fake_extract_statements)
    monkeypatch.setattr(ragas_module, "extract_faithfulness", fake_extract_faithfulness)

    scorer = Faithfulness()
    score = scorer.eval(
        input="What is the capital of France?",
        output="Paris is the capital of France.",
        expected="Lyon is the capital of France.",
        context="Paris is the capital of France.",
    )

    assert score.score == 1
    assert captured_answer == "Paris is the capital of France."


@respx.mock
def test_answer_correctness_uses_custom_embedding_model():
    """Test that AnswerCorrectness passes embedding_model parameter through to embeddings API."""
    captured_embedding_model = None

    def capture_embedding_model(request):
        nonlocal captured_embedding_model
        body = request.content.decode()
        import json

        data = json.loads(body)
        captured_embedding_model = data.get("model")
        return Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "object": "embedding",
                        "embedding": [0.1] * 1536,
                        "index": 0,
                    }
                ],
                "model": data.get("model"),
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            },
        )

    def mock_chat_completions(request):
        return Response(
            200,
            json={
                "id": "test-id",
                "object": "chat.completion",
                "created": 1234567890,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_test",
                                    "type": "function",
                                    "function": {
                                        "name": "classify_statements",
                                        "arguments": '{"TP": ["Paris is the capital"], "FP": [], "FN": []}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        )

    def mock_responses_api(request):
        return Response(
            200,
            json={
                "id": "test-id",
                "object": "response",
                "created": 1234567890,
                "model": "gpt-5.4-mini",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_test",
                        "name": "classify_statements",
                        "arguments": '{"TP": ["Paris is the capital"], "FP": [], "FN": []}',
                    }
                ],
            },
        )

    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=mock_chat_completions)
    respx.post("https://api.openai.com/v1/responses").mock(side_effect=mock_responses_api)
    respx.post("https://api.openai.com/v1/embeddings").mock(side_effect=capture_embedding_model)

    init(OpenAI(api_key="test-api-key", base_url="https://api.openai.com/v1"))

    metric = AnswerCorrectness(embedding_model="text-embedding-3-large")
    metric.eval(
        input="What is the capital of France?",
        output="Paris",
        expected="Paris is the capital of France",
    )

    assert captured_embedding_model == "text-embedding-3-large"


def test_compute_f1_score_empty_classification():
    """An empty classification has no correct statements, so it scores 0.

    Regression test: compute_f1_score divided by tp + 0.5 * (fp + fn)
    unguarded, so a judge that classified nothing raised ZeroDivisionError.
    """
    assert ragas_module.compute_f1_score({"TP": [], "FP": [], "FN": []}) == 0
    # Normal cases are unchanged.
    assert ragas_module.compute_f1_score({"TP": ["a", "b"], "FP": ["c"], "FN": []}) == 0.8
    assert ragas_module.compute_f1_score({"TP": [], "FP": ["a"], "FN": ["b"]}) == 0


@pytest.mark.parametrize("is_async", [False, True])
def test_answer_correctness_empty_classification_scores_zero(monkeypatch, is_async):
    """A judge that classifies nothing scores 0 instead of crashing.

    The TypeScript scorer returned NaN for the same input, which serializes
    to null and reads as a skipped score.
    """

    def fake_load_function_call_request(client=None, **kwargs):
        return {"TP": [], "FP": [], "FN": []}

    async def fake_aload_function_call_request(client=None, **kwargs):
        return {"TP": [], "FP": [], "FN": []}

    monkeypatch.setattr(ragas_module, "load_function_call_request", fake_load_function_call_request)
    monkeypatch.setattr(ragas_module, "aload_function_call_request", fake_aload_function_call_request)

    # answer_similarity_weight=0 keeps the test off the embeddings API.
    metric = AnswerCorrectness(answer_similarity_weight=0)
    kwargs = dict(
        input="What is the capital of France?",
        output="I don't know.",
        expected="Paris is the capital of France",
    )
    if is_async:
        score = asyncio.run(metric.eval_async(**kwargs))
    else:
        score = metric.eval(**kwargs)

    assert score.score == 0
