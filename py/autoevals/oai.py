import asyncio
import inspect
import os
import sys
import textwrap
import time
import warnings
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional, Protocol, TypedDict, TypeVar, Union, cast, runtime_checkable

GATEWAY_URL = "https://gateway.braintrust.dev"


def _gateway_url() -> str:
    return os.environ.get("BRAINTRUST_AI_GATEWAY_URL", "").strip() or GATEWAY_URL


def _is_gateway_url(base_url: str) -> bool:
    normalized_base_url = base_url.rstrip("/")
    return normalized_base_url == GATEWAY_URL or normalized_base_url == _gateway_url().rstrip("/")


class DefaultModelConfig(TypedDict, total=False):
    """Configuration for default models used by Autoevals.

    This is used when passing the object form of `default_model` to `init()`.

    Attributes:
        completion: Default model for LLM-as-a-judge evaluations.
        embedding: Default model for embedding-based evaluations.
    """

    completion: str
    embedding: str


@runtime_checkable
class ChatCompletions(Protocol):
    create: Callable[..., Any]


@runtime_checkable
class Chat(Protocol):
    @property
    def completions(self) -> ChatCompletions: ...


@runtime_checkable
class Embeddings(Protocol):
    create: Callable[..., Any]


@runtime_checkable
class Moderations(Protocol):
    create: Callable[..., Any]


@runtime_checkable
class Responses(Protocol):
    create: Callable[..., Any]


@runtime_checkable
class OpenAIV1Module(Protocol):
    class OpenAI(Protocol):
        # Core API resources
        @property
        def chat(self) -> Chat: ...

        @property
        def embeddings(self) -> Embeddings: ...

        @property
        def moderations(self) -> Moderations: ...

        @property
        def responses(self) -> Responses: ...

        # Configuration
        @property
        def api_key(self) -> str: ...

        @property
        def organization(self) -> str | None: ...

        @property
        def base_url(self) -> str | Any | None: ...

    class AsyncOpenAI(OpenAI): ...

    class RateLimitError(Exception): ...


# TODO: we're removing v0 support in the next release
@runtime_checkable
class OpenAIV0Module(Protocol):
    class ChatCompletion(Protocol):
        acreate: Callable[..., Any]
        create: Callable[..., Any]

    class Embedding(Protocol):
        acreate: Callable[..., Any]
        create: Callable[..., Any]

    class Moderation(Protocol):
        acreate: Callable[..., Any]
        create: Callable[..., Any]

    api_key: str | None
    api_base: str | None
    base_url: str | None

    class error(Protocol):
        class RateLimitError(Exception): ...


_openai_module: OpenAIV1Module | OpenAIV0Module | None = None


def get_openai_module() -> OpenAIV1Module | OpenAIV0Module:
    global _openai_module

    if _openai_module is not None:
        return _openai_module

    import openai  # type: ignore

    _openai_module = cast(Union[OpenAIV1Module, OpenAIV0Module], openai)
    return _openai_module


def is_gpt5_model(model: str) -> bool:
    """Check if a model name indicates a GPT-5 class model."""
    return model.startswith("gpt-5")


def _uses_responses_api(model: str) -> bool:
    """Check if a model requires the Responses API for function tools."""
    return is_gpt5_model(model) or model.startswith("gpt-6")


@dataclass
class LLMClient:
    """A client wrapper for LLM operations that supports both OpenAI SDK v0 and v1.

    This class provides a consistent interface for common LLM operations regardless of the
    underlying OpenAI SDK version. It's designed to be extensible for custom implementations.

    Attributes:
        openai: The OpenAI module or client instance (either v0 or v1 SDK).
        complete: Completion function that creates chat completions.
            - For v0: openai.ChatCompletion.create or acreate
            - For v1: openai.chat.completions.create
        embed: Embedding function that creates embeddings.
            - For v0: openai.Embedding.create or acreate
            - For v1: openai.embeddings.create
        moderation: Moderation function that creates content moderations.
            - For v0: openai.Moderations.create or acreate
            - For v1: openai.moderations.create
        RateLimitError: The rate limit exception class for the SDK version.
            - For v0: openai.error.RateLimitError
            - For v1: openai.RateLimitError
        is_async: Whether the client is async (only used for v0 autoconfiguration).

    Note:
        If using async OpenAI methods you must use the async methods in Autoevals.
        The client will automatically configure itself if methods are not provided.

    Example:
        ```python
        # Using with OpenAI v1
        import openai
        client = openai.OpenAI()  # Configure with your settings
        llm = LLMClient(openai=client)  # Methods will be auto-configured

        # Or with explicit method configuration
        llm = LLMClient(
            openai=client,
            complete=client.chat.completions.create,
            embed=client.embeddings.create,
            moderation=client.moderations.create,
            RateLimitError=openai.RateLimitError
        )

        # Extending for custom implementation
        @dataclass
        class CustomLLMClient(LLMClient):
            def complete(self, **kwargs):
                # make adjustments as needed
                return self.openai.chat.completions.create(**kwargs)
        ```
    """

    openai: OpenAIV0Module | OpenAIV1Module.OpenAI
    complete: Callable[..., Any] = None  # type: ignore # Set in __post_init__
    embed: Callable[..., Any] = None  # type: ignore # Set in __post_init__
    moderation: Callable[..., Any] = None  # type: ignore # Set in __post_init__
    RateLimitError: type[Exception] = None  # type: ignore # Set in __post_init__
    is_async: bool = False
    _is_wrapped: bool = False

    def __post_init__(self):
        NamedWrapper, wrap_openai = get_openai_wrappers()

        has_customization = self.complete is not None or self.embed is not None or self.moderation is not None  # type: ignore  # Pyright doesn't understand our design choice

        # avoid wrapping if we have custom methods (the user may intend not to wrap)
        if not has_customization and not isinstance(self.openai, NamedWrapper):
            self.openai = wrap_openai(self.openai)

        self._is_wrapped = isinstance(self.openai, NamedWrapper) or (
            not has_customization and wrap_openai.__module__.startswith("braintrust.")
        )

        openai_module = get_openai_module()

        if hasattr(openai_module, "OpenAI"):
            openai_module = cast(OpenAIV1Module, openai_module)
            self.openai = cast(OpenAIV1Module.OpenAI, self.openai)

            # v1
            chat_complete = self.openai.chat.completions.create
            responses_create = self.openai.responses.create

            def convert_responses_to_chat_completion(response: Any) -> dict[str, Any]:
                """Convert Responses API response to Chat Completions format."""
                # Handle both object and dict responses
                has_output = False
                if isinstance(response, dict):
                    has_output = "output" in response and response["output"] is not None
                    resp_dict = response
                elif hasattr(response, "output"):
                    has_output = True
                    # Convert response object to dict if needed
                    if hasattr(response, "model_dump"):
                        resp_dict = response.model_dump()
                    elif hasattr(response, "dict"):
                        resp_dict = response.dict()
                    else:
                        resp_dict = response
                else:
                    return response  # Return raw response if no output

                # Extract text content and tool calls from output array
                content = None
                tool_calls = []

                if has_output:
                    output_list = resp_dict.get("output", [])
                    if output_list is None:
                        output_list = []
                    for item in output_list:
                        item_type = item.get("type")
                        if item_type in ("output_text", "text"):
                            content = item.get("content") or item.get("text")
                        elif item_type in ("function_call", "custom_tool_call"):
                            # Convert Responses API tool call format to Chat Completions format
                            tool_calls.append(
                                {
                                    "id": item.get("call_id"),
                                    "type": "function",
                                    "function": {
                                        "name": item.get("name"),
                                        "arguments": item.get("arguments"),
                                    },
                                }
                            )

                    # Transform to Chat Completions format
                    message = {
                        "role": "assistant",
                        "content": content,
                    }
                    if tool_calls:
                        message["tool_calls"] = tool_calls

                    return {
                        "id": resp_dict.get("id"),
                        "object": "chat.completion",
                        "created": resp_dict.get("created", int(time.time())),
                        "model": resp_dict.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": resp_dict.get("stop_reason", "stop"),
                            }
                        ],
                    }

                return response  # Fallback to raw response

            def prepare_responses_params(kwargs: dict[str, Any]) -> dict[str, Any]:
                """Prepare parameters for Responses API from Chat Completions params."""
                responses_params = {
                    "model": kwargs["model"],
                    "input": kwargs["messages"],
                }

                # Transform tools from Chat Completions format to Responses API format
                if "tools" in kwargs:
                    tools = []
                    for tool in kwargs["tools"]:
                        if isinstance(tool, dict) and tool.get("type") == "function":
                            tools.append(
                                {
                                    "type": "function",
                                    "name": tool["function"]["name"],
                                    "description": tool["function"].get("description"),
                                    "parameters": tool["function"].get("parameters"),
                                }
                            )
                        else:
                            tools.append(tool)
                    responses_params["tools"] = tools

                # Transform tool_choice format
                if "tool_choice" in kwargs:
                    tool_choice = kwargs["tool_choice"]
                    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
                        responses_params["tool_choice"] = "required"
                    elif tool_choice in ["auto", "none"]:
                        responses_params["tool_choice"] = tool_choice
                    else:
                        responses_params["tool_choice"] = "required"

                # Copy supported parameters
                if "temperature" in kwargs:
                    responses_params["temperature"] = kwargs["temperature"]
                # The Responses API nests this under reasoning.effort, unlike Chat Completions.
                if "reasoning_effort" in kwargs:
                    responses_params["reasoning"] = {"effort": kwargs["reasoning_effort"]}

                return responses_params

            def prepare_chat_params(kwargs: dict[str, Any]) -> dict[str, Any]:
                """Send parameters the OpenAI SDK does not know in the request body."""
                extra = {k: kwargs.pop(k) for k in ("reasoning_enabled", "reasoning_budget") if k in kwargs}
                if extra:
                    kwargs["extra_body"] = {**kwargs.get("extra_body", {}), **extra}
                return kwargs

            if self.is_async:

                async def complete_wrapper(**kwargs: Any) -> Any:
                    model = kwargs.get("model", "")
                    # Strip use_responses_api so it is never forwarded to either API.
                    use_responses_api = kwargs.pop("use_responses_api", False)
                    if _uses_responses_api(model) or use_responses_api:
                        responses_params = prepare_responses_params(kwargs)
                        response = await responses_create(**responses_params)
                        return convert_responses_to_chat_completion(response)
                    return await chat_complete(**prepare_chat_params(kwargs))

            else:

                def complete_wrapper(**kwargs: Any) -> Any:
                    model = kwargs.get("model", "")
                    # Strip use_responses_api so it is never forwarded to either API.
                    use_responses_api = kwargs.pop("use_responses_api", False)
                    if _uses_responses_api(model) or use_responses_api:
                        responses_params = prepare_responses_params(kwargs)
                        response = responses_create(**responses_params)
                        # init() builds this wrapper for async clients too.
                        if inspect.isawaitable(response):

                            async def convert_awaited() -> Any:
                                return convert_responses_to_chat_completion(await response)

                            return convert_awaited()
                        return convert_responses_to_chat_completion(response)
                    return chat_complete(**prepare_chat_params(kwargs))

            self.complete = complete_wrapper
            self.embed = self.openai.embeddings.create
            self.moderation = self.openai.moderations.create
            self.RateLimitError = openai_module.RateLimitError
        else:
            openai_module = cast(OpenAIV0Module, openai_module)
            self.openai = cast(OpenAIV0Module, self.openai)

            # v0
            self.complete = self.openai.ChatCompletion.acreate if self.is_async else self.openai.ChatCompletion.create
            self.embed = self.openai.Embedding.acreate if self.is_async else self.openai.Embedding.create
            self.moderation = self.openai.Moderation.acreate if self.is_async else self.openai.Moderation.create
            self.RateLimitError = openai_module.error.RateLimitError

    @property
    def is_wrapped(self) -> bool:
        return self._is_wrapped


_client_var = ContextVar[Optional[LLMClient]]("client")
_default_model_var = ContextVar[Optional[str]]("default_model")
_default_embedding_model_var = ContextVar[Optional[str]]("default_embedding_model")

T = TypeVar("T")

_named_wrapper: type[Any] | None = None
_wrap_openai: Callable[[Any], Any] | None = None


def get_openai_wrappers() -> tuple[type[Any], Callable[[Any], Any]]:
    global _named_wrapper, _wrap_openai

    if _named_wrapper is not None and _wrap_openai is not None:
        return _named_wrapper, _wrap_openai

    try:
        from braintrust.oai import NamedWrapper as BraintrustNamedWrapper  # type: ignore
        from braintrust.oai import wrap_openai  # type: ignore

        _named_wrapper = cast(type[Any], BraintrustNamedWrapper)
    except ImportError:

        class NamedWrapper:
            pass

        def wrap_openai(openai: T) -> T:
            return openai

        _named_wrapper = NamedWrapper

    _wrap_openai = cast(Callable[[Any], Any], wrap_openai)
    return _named_wrapper, _wrap_openai


Client = Union[LLMClient, OpenAIV0Module, OpenAIV1Module.OpenAI]


def resolve_client(client: Client, is_async: bool = False) -> LLMClient:
    if isinstance(client, LLMClient):
        return client
    return LLMClient(openai=client, is_async=is_async)


def init(
    client: Client | None = None,
    is_async: bool = False,
    default_model: str | DefaultModelConfig | None = None,
):
    """Initialize Autoevals with an optional custom LLM client and default models.

    This function sets up the global client context for Autoevals to use. If no client is provided,
    the default OpenAI client will be used.

    Args:
        client: The client to use for LLM operations. Can be one of:
            - None: Resets the global client
            - LLMClient: Used directly as provided
            - OpenAIV0Module: Wrapped in a new LLMClient instance (OpenAI SDK v0)
            - OpenAIV1: Wrapped in a new LLMClient instance (OpenAI SDK v1)
        is_async: Whether to create a client with async operations. Defaults to False.
            Deprecated: Use the `client` argument directly with your desired async/sync configuration.
        default_model: The default model(s) to use for evaluations when not specified per-call.
            Can be either:
            - A string (for backward compatibility): Sets the default completion model only.
              Defaults to "gpt-6-luna" if not set.
            - A dictionary with "completion" and/or "embedding" keys: Allows setting default
              models for different evaluation types. Only the specified models are updated;
              others remain unchanged.

            When using non-OpenAI providers via the Braintrust Gateway, set this to the
            appropriate model string (e.g., "claude-sonnet-4-6").

    Example:
        String form (backward compatible)::

            from autoevals import init
            init(default_model="gpt-6.2-sol")

        Object form - set both models::

            from openai import OpenAI
            from autoevals import init

            init(
                client=OpenAI(
                    api_key=os.environ["BRAINTRUST_API_KEY"],
                    base_url=os.getenv("BRAINTRUST_AI_GATEWAY_URL") or "https://gateway.braintrust.dev",
                ),
                default_model={
                    "completion": "claude-sonnet-4-6",
                    "embedding": "text-embedding-3-large",
                },
            )

        Object form - set only embedding model::

            init(
                default_model={
                    "embedding": "text-embedding-3-large",
                }
            )
    """
    _client_var.set(resolve_client(client, is_async=is_async) if client else None)

    if isinstance(default_model, str):
        # String form: sets completion model only, resets embedding to default
        _default_model_var.set(default_model)
        _default_embedding_model_var.set(None)
    elif default_model:
        # Object form: only update models that are explicitly provided
        if "completion" in default_model:
            _default_model_var.set(default_model["completion"])
        if "embedding" in default_model:
            _default_embedding_model_var.set(default_model["embedding"])
    else:
        # No default_model: reset both to defaults
        _default_model_var.set(None)
        _default_embedding_model_var.set(None)


def get_default_model() -> str:
    """Get the configured default completion model, or "gpt-6-luna" if not set."""
    return _default_model_var.get(None) or "gpt-6-luna"


def get_default_embedding_model() -> str:
    """Get the configured default embedding model, or "text-embedding-ada-002" if not set."""
    return _default_embedding_model_var.get(None) or "text-embedding-ada-002"


warned_deprecated_api_key_base_url = False


def prepare_openai(
    client: Client | None = None,
    is_async: bool = False,
    api_key: str | None = None,
    base_url: str | None = None,
):
    """Prepares and configures an OpenAI client for use with AutoEval.

    This function handles both v0 and v1 of the OpenAI SDK, configuring the client
    with the appropriate authentication and base URL settings.

    We will also attempt to enable Braintrust tracing export, if you've configured tracing.

    Args:
        client (Optional[LLMClient], optional): Existing LLMClient instance.
            If provided, this client will be used instead of creating a new one.

        is_async (bool, optional): Whether to create a client with async operations. Defaults to False.
            Deprecated: Use the `client` argument and set the `openai` with the async/sync that you'd like to use.

        api_key (str, optional): OpenAI API key. If not provided, will look for
            OPENAI_API_KEY or BRAINTRUST_API_KEY in environment variables.
            Deprecated: Use the `client` argument and set the `openai`.

        base_url (str, optional): Base URL for API requests. If not provided, will
            use OPENAI_BASE_URL from environment or fall back to BRAINTRUST_AI_GATEWAY_URL
            or GATEWAY_URL.
            Deprecated: Use the `client` argument and set the `openai`.

    Returns:
        LLMClient: The configured LLMClient instance, or the client you've provided

    Raises:
        ImportError: If the OpenAI package is not installed
    """
    client = client or _client_var.get(None)
    if client is not None:
        return resolve_client(client, is_async=is_async)

    try:
        openai_module = get_openai_module()
    except Exception as e:
        print(
            textwrap.dedent(f"""\
            Unable to import openai: {e}

            Please install it, e.g. with

            pip install 'openai'
            """),
            file=sys.stderr,
        )
        raise

    global warned_deprecated_api_key_base_url
    if not warned_deprecated_api_key_base_url and (api_key is not None or base_url is not None):
        warnings.warn(
            "The api_key and base_url parameters are deprecated. Please use init() or call with client instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        warned_deprecated_api_key_base_url = True

    if base_url is None:
        base_url = os.environ.get("OPENAI_BASE_URL") or _gateway_url()
    # prepare the default openai sdk, if not provided
    if api_key is None:
        if _is_gateway_url(base_url):
            api_key = os.environ.get("BRAINTRUST_API_KEY") or os.environ.get("OPENAI_API_KEY")
        else:
            api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("BRAINTRUST_API_KEY")

    if hasattr(openai_module, "OpenAI"):
        openai_module = cast(OpenAIV1Module, openai_module)

        # v1 API
        if is_async:
            openai_obj = openai_module.AsyncOpenAI(api_key=api_key, base_url=base_url)  # type: ignore
        else:
            openai_obj = openai_module.OpenAI(api_key=api_key, base_url=base_url)  # type: ignore
    else:
        openai_module = cast(OpenAIV0Module, openai_module)

        # v0 API
        if api_key:
            openai_module.api_key = api_key
        openai_module.api_base = base_url
        openai_obj = openai_module

    return LLMClient(openai=openai_obj, is_async=is_async)


def post_process_response(resp: Any) -> dict[str, Any]:
    # This normalizes against craziness in OpenAI v0 vs. v1
    if isinstance(resp, dict):
        # Already a dict (from Responses API transformation)
        return resp
    elif hasattr(resp, "to_dict"):
        # v0
        return resp.to_dict()
    else:
        # v1
        return resp.dict()


def set_span_purpose(kwargs: dict[str, Any]) -> None:
    kwargs.setdefault("span_info", {}).setdefault("span_attributes", {})["purpose"] = "scorer"


def run_cached_request(
    *,
    client: LLMClient | None = None,
    request_type: str = "complete",
    api_key: str | None = None,
    base_url: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    wrapper = prepare_openai(client=client, is_async=False, api_key=api_key, base_url=base_url)
    if wrapper.is_wrapped:
        set_span_purpose(kwargs)

    retries = 0
    sleep_time = 0.1
    resp = None
    while retries < 100:
        try:
            resp = post_process_response(getattr(wrapper, request_type)(**kwargs))
            break
        except wrapper.RateLimitError:
            sleep_time *= 1.5
            time.sleep(sleep_time)
            retries += 1

    if resp is None:
        raise RuntimeError("Failed to get response after maximum retries")
    return resp


async def arun_cached_request(
    *,
    client: LLMClient | None = None,
    request_type: str = "complete",
    api_key: str | None = None,
    base_url: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    wrapper = prepare_openai(client=client, is_async=True, api_key=api_key, base_url=base_url)
    if wrapper.is_wrapped:
        set_span_purpose(kwargs)

    retries = 0
    sleep_time = 0.1
    resp = None
    while retries < 100:
        try:
            resp = post_process_response(await getattr(wrapper, request_type)(**kwargs))
            break
        except wrapper.RateLimitError:
            # Just assume it's a rate limit error
            sleep_time *= 1.5
            await asyncio.sleep(sleep_time)
            retries += 1

    if resp is None:
        raise RuntimeError("Failed to get response after maximum retries")

    return resp
