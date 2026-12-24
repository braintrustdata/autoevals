import asyncio
import json
import sys
from typing import Any, cast

import openai
import pytest
import respx
from braintrust.oai import NamedWrapper, wrap_openai

from autoevals import init  # type: ignore[import]
from autoevals.llm import LLMClassifier  # type: ignore[import]
from autoevals.oai import (  # type: ignore[import]
    GATEWAY_URL,
    LLMClient,
    OpenAIV0Module,
    OpenAIV1Module,
    _named_wrapper,  # type: ignore[import]  # Accessing private members for testing
    _wrap_openai,  # type: ignore[import]  # Accessing private members for testing
    get_default_model,
    get_openai_wrappers,
    prepare_openai,
)


def unwrap_named_wrapper(obj: NamedWrapper | OpenAIV1Module.OpenAI | OpenAIV0Module) -> Any:
    return getattr(obj, "_NamedWrapper__wrapped", obj)


@pytest.fixture(autouse=True)
def reset_env_and_client(monkeypatch: pytest.MonkeyPatch):
    """Reset environment variables and client before each test."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://test-url")
    monkeypatch.delenv("BRAINTRUST_AI_GATEWAY_URL", raising=False)
    monkeypatch.setattr("autoevals.oai._named_wrapper", None)
    monkeypatch.setattr("autoevals.oai._wrap_openai", None)
    monkeypatch.setattr("autoevals.oai._openai_module", None)

    init(None)

    yield


def test_prepare_openai_uses_unwrapped_global_client():
    openai_obj = openai.OpenAI(api_key="api-key", base_url="http://test")
    client = LLMClient(
        openai=openai_obj,
        complete=openai_obj.chat.completions.create,
        embed=openai_obj.embeddings.create,
        moderation=openai_obj.moderations.create,
        RateLimitError=openai.RateLimitError,
    )

    init(client)

    prepared_client = prepare_openai()

    assert prepared_client == client
    assert not prepared_client.is_wrapped
    assert prepared_client.openai == openai_obj
    assert prepared_client.complete is client.complete
    assert prepared_client.openai.api_key == "api-key"


def test_init_creates_llmclient_if_needed():
    openai_obj = openai.OpenAI()
    init(openai_obj)

    prepared_client = prepare_openai()

    assert isinstance(prepared_client, LLMClient)
    assert unwrap_named_wrapper(prepared_client.openai) == openai_obj


def test_init_creates_async_llmclient_if_needed(mock_openai_v0: OpenAIV0Module):
    init(mock_openai_v0, is_async=True)

    prepared_client = prepare_openai()

    assert isinstance(prepared_client, LLMClient)
    assert prepared_client.complete.__name__ == "acreate"


def test_prepare_openai_defaults():
    prepared_client = prepare_openai()

    assert isinstance(prepared_client, LLMClient)
    openai_obj = unwrap_named_wrapper(prepared_client.openai)
    assert isinstance(openai_obj, openai.OpenAI)
    assert callable(prepared_client.complete)
    assert prepared_client.complete.__name__ == "complete_wrapper"
    assert openai_obj.api_key == "test-key"
    assert openai_obj.base_url == "http://test-url"


def test_prepare_openai_defaults_to_gateway(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("BRAINTRUST_AI_GATEWAY_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("BRAINTRUST_API_KEY", "braintrust-key")

    prepared_client = prepare_openai()

    openai_obj = unwrap_named_wrapper(prepared_client.openai)
    assert openai_obj.api_key == "braintrust-key"
    assert str(openai_obj.base_url).rstrip("/") == GATEWAY_URL


def test_prepare_openai_uses_configured_gateway_url(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("BRAINTRUST_AI_GATEWAY_URL", "  https://gateway.example.com  ")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("BRAINTRUST_API_KEY", "braintrust-key")

    prepared_client = prepare_openai()

    openai_obj = unwrap_named_wrapper(prepared_client.openai)
    assert openai_obj.api_key == "braintrust-key"
    assert str(openai_obj.base_url).rstrip("/") == "https://gateway.example.com"


def test_prepare_openai_with_plain_openai():
    client = openai.OpenAI(api_key="api-key", base_url="http://test")
    prepared_client = prepare_openai(client=client)

    assert isinstance(prepared_client.openai, openai.OpenAI)


def test_prepare_openai_async():
    prepared_client = prepare_openai(is_async=True)

    assert isinstance(prepared_client, LLMClient)
    assert isinstance(prepared_client.openai, openai.AsyncOpenAI)

    assert callable(prepared_client.complete)
    assert prepared_client.complete.__name__ == "complete_wrapper"
    assert prepared_client.is_async


def test_prepare_openai_wraps_once():
    openai_obj = cast(OpenAIV1Module.OpenAI, wrap_openai(openai.OpenAI(api_key="api-key", base_url="http://test")))

    client = LLMClient(openai_obj)

    init(client)

    prepared_client = prepare_openai()

    assert prepared_client is client
    assert prepared_client.openai is openai_obj


def test_prepare_openai_handles_missing_braintrust(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "braintrust.oai", None)

    prepared_client = prepare_openai()

    assert isinstance(prepared_client, LLMClient)
    assert not prepared_client.is_wrapped
    assert isinstance(prepared_client.openai, openai.OpenAI)


def test_get_openai_wrappers_caches_imports():
    original_wrapper = _named_wrapper
    original_wrap_fn = _wrap_openai

    # First call should set the cache
    wrapper1, wrap_fn1 = get_openai_wrappers()

    # Second call should use cache
    wrapper2, wrap_fn2 = get_openai_wrappers()

    # Verify we got same objects back
    assert wrapper2 is wrapper1
    assert wrap_fn2 is wrap_fn1

    # Verify they're different from the original None values
    assert wrapper2 is not original_wrapper
    assert wrap_fn2 is not original_wrap_fn


def test_prepare_openai_raises_on_missing_openai(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "openai", None)

    with pytest.raises(ImportError):
        prepare_openai()


@pytest.fixture
def mock_openai_v0(monkeypatch: pytest.MonkeyPatch):
    """Mock the OpenAI v0 SDK for testing."""

    class MockOpenAIV0:
        __module__ = "openai"
        api_key = None
        api_base = None

        class ChatCompletion:
            __module__ = "openai"

            @staticmethod
            def create(*args: Any, **kwargs: Any):
                pass

            @staticmethod
            def acreate(*args: Any, **kwargs: Any):
                pass

        class Embedding:
            __module__ = "openai"

            @staticmethod
            def create(*args: Any, **kwargs: Any):
                pass

            @staticmethod
            def acreate(*args: Any, **kwargs: Any):
                pass

        class Moderation:
            __module__ = "openai"

            @staticmethod
            def create(*args: Any, **kwargs: Any):
                pass

            @staticmethod
            def acreate(*args: Any, **kwargs: Any):
                pass

        class error:
            __module__ = "openai"

            class RateLimitError(Exception):
                __module__ = "openai"
                pass

    mock_openai = MockOpenAIV0()
    monkeypatch.setitem(sys.modules, "openai", mock_openai)
    return cast(OpenAIV0Module, mock_openai)


def test_prepare_openai_v0_sdk(mock_openai_v0: OpenAIV0Module):
    prepared_client = prepare_openai()

    assert prepared_client.openai.api_key == "test-key"
    assert prepared_client.complete.__name__ == "create"


def test_prepare_openai_v0_async(mock_openai_v0: OpenAIV0Module):
    prepared_client = prepare_openai(is_async=True)

    assert prepared_client.openai.api_key == "test-key"

    assert prepared_client.complete.__name__ == "acreate"


def test_prepare_openai_v0_with_client(mock_openai_v0: OpenAIV0Module):
    client = LLMClient(openai=mock_openai_v0, is_async=True)

    prepared_client = prepare_openai(client=client)

    assert prepared_client.openai.api_key is mock_openai_v0.api_key  # must be set by the user
    assert prepared_client.complete.__name__ == "acreate"


def test_get_default_model_returns_gpt_6_luna_by_default():
    """Test that get_default_model returns gpt-6-luna when no default is configured."""
    # Reset init to clear any previous default model
    init(None)
    assert get_default_model() == "gpt-6-luna"


def test_init_sets_default_model():
    """Test that init sets the default model correctly."""
    init(None, default_model="claude-sonnet-4-6")
    assert get_default_model() == "claude-sonnet-4-6"

    # Reset
    init(None)


def test_init_can_reset_default_model():
    """Test that init can reset the default model to gpt-6-luna."""
    init(None, default_model="claude-sonnet-4-6")
    assert get_default_model() == "claude-sonnet-4-6"

    init(None, default_model=None)
    assert get_default_model() == "gpt-6-luna"


def test_init_can_set_both_client_and_default_model():
    """Test that init can set both client and default model together."""
    client = openai.OpenAI(api_key="api-key", base_url="http://test")
    init(client, default_model="gpt-6.2-sol")

    prepared_client = prepare_openai()

    # Unwrap to check it's the same client
    assert unwrap_named_wrapper(prepared_client.openai) == client

    assert get_default_model() == "gpt-6.2-sol"

    # Reset
    init(None)


@respx.mock
@pytest.mark.parametrize("is_async", [False, True])
def test_reasoning_params_are_sent_in_request_body(is_async):
    tool_call = {
        "id": "call_test",
        "type": "function",
        "function": {"name": "select_choice", "arguments": '{"choice": "1"}'},
    }
    route = respx.post(path__regex=r".*/chat/completions$").respond(
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "claude-sonnet-4-6",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "tool_calls": [tool_call]}}
            ],
        }
    )
    client_class = openai.AsyncOpenAI if is_async else openai.OpenAI
    classifier = LLMClassifier(
        "test",
        "{{output}}",
        {"1": 1},
        model="claude-sonnet-4-6",
        reasoning_enabled=True,
        reasoning_budget=2048,
        client=client_class(api_key="test", base_url="https://api.openai.com/v1"),
    )

    result = asyncio.run(classifier.eval_async(output="6")) if is_async else classifier.eval(output="6")

    assert result.score == 1
    body = json.loads(route.calls.last.request.content)
    assert (body["reasoning_enabled"], body["reasoning_budget"]) == (True, 2048)
