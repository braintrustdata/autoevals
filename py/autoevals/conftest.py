"""Pytest configuration and fixtures for autoevals tests."""

import openai
import pytest
import respx
import respx.mocks
from httpx import Response

if int(openai.__version__.split(".")[0]) >= 3:
    # openai 3 sends requests through httpx2, which respx only intercepts with the httpcore2 mocker.
    import pytest_httpx2  # noqa: F401

    respx.mocks.DEFAULT_MOCKER = "httpcore2"


@pytest.fixture
def mock_responses_api():
    """Mock the OpenAI Responses API with a default handler."""
    # Provides a default mock for the Responses API endpoint
    # Tests can use this fixture or define their own mocks
    route = respx.route(method="POST", path__regex=r".*/responses$")

    def responses_handler(request):
        """Default handler that returns a Responses API format response."""
        return Response(
            200,
            json={
                "id": "resp-test",
                "object": "response",
                "created": 1234567890,
                "model": "gpt-5.4-mini",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_test",
                        "name": "select_choice",
                        "arguments": '{"choice": "A", "reasons": "Test reasoning"}',
                    }
                ],
            },
        )

    route.mock(side_effect=responses_handler)
    yield
