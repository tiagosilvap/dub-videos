"""Unit tests for the GPT-4o translation provider."""

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

from dubbing.config import CostRates, TranslationConfig
from dubbing.models.segment import Segment
from dubbing.providers.gpt4o import (
    GPT4oTranslationProvider,
    _build_system_prompt,
    _build_user_message,
    _is_only_technical,
)
from dubbing.utils.retry import RetryPolicy


@pytest.fixture
def translation_config():
    """Default translation configuration."""
    return TranslationConfig(
        name="gpt4o",
        api_key="test-api-key-123",
        model="gpt-4o",
        temperature=0.3,
        max_context_segments=3,
    )


@pytest.fixture
def cost_rates():
    """Default cost rates."""
    return CostRates()


@pytest.fixture
def retry_policy():
    """Retry policy with no delays for testing."""
    return RetryPolicy(max_attempts=3, base_delay=0.0)


@pytest.fixture
def provider(translation_config, cost_rates, retry_policy):
    """GPT-4o translation provider instance for testing."""
    return GPT4oTranslationProvider(
        config=translation_config,
        cost_rates=cost_rates,
        retry_policy=retry_policy,
    )


@pytest.fixture
def sample_segment():
    """A sample segment for translation."""
    return Segment(
        id="seg_001",
        start_ms=1000,
        end_ms=5000,
        text="In this tutorial, we will learn how to deploy a containerized application using Docker.",
        speaker="narrator",
        confidence=0.95,
    )


@pytest.fixture
def context_segments():
    """Context segments for translation."""
    before = [
        Segment(id="seg_000", start_ms=0, end_ms=1000, text="Welcome to this course on DevOps."),
    ]
    after = [
        Segment(id="seg_002", start_ms=5000, end_ms=9000, text="First, let's set up our Dockerfile."),
    ]
    return before, after


def _mock_openai_response(content: str, status_code: int = 200) -> httpx.Response:
    """Create a mock OpenAI API response."""
    body = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }
    return httpx.Response(status_code, json=body)


class TestIsOnlyTechnical:
    """Tests for the _is_only_technical helper function."""

    def test_pure_code_identifier(self):
        assert _is_only_technical("getUserById") is True

    def test_pure_cli_command(self):
        assert _is_only_technical("git push --force") is True

    def test_file_path(self):
        assert _is_only_technical("./src/main.py") is True

    def test_url(self):
        assert _is_only_technical("https://api.example.com/v1/users") is True

    def test_multiple_technical_terms(self):
        assert _is_only_technical("Docker Kubernetes deploy") is True

    def test_natural_language_text(self):
        assert _is_only_technical("Let's create a new function to handle this case") is False

    def test_mixed_content(self):
        assert _is_only_technical("We will use Docker to deploy our application") is False

    def test_class_name_only(self):
        assert _is_only_technical("MyAppComponent") is True

    def test_snake_case_only(self):
        assert _is_only_technical("my_variable_name") is True

    def test_dotted_path(self):
        assert _is_only_technical("os.path.join") is True


class TestBuildSystemPrompt:
    """Tests for the system prompt builder."""

    def test_contains_translation_instruction(self):
        prompt = _build_system_prompt()
        assert "Brazilian Portuguese" in prompt
        assert "pt-BR" in prompt

    def test_contains_term_preservation_rules(self):
        prompt = _build_system_prompt()
        assert "PRESERVE" in prompt
        assert "programming language" in prompt.lower()
        assert "framework" in prompt.lower()
        assert "CLI commands" in prompt

    def test_contains_glossary_instruction(self):
        prompt = _build_system_prompt()
        assert "glossary" in prompt.lower()

    def test_instructs_only_translated_text(self):
        prompt = _build_system_prompt()
        assert "ONLY the translated text" in prompt


class TestBuildUserMessage:
    """Tests for the user message builder."""

    def test_includes_segment_text(self, sample_segment):
        msg = _build_user_message(sample_segment, [], [])
        assert sample_segment.text in msg

    def test_includes_context_before(self, sample_segment):
        ctx_before = [
            Segment(id="ctx_0", start_ms=0, end_ms=500, text="Previous sentence here.")
        ]
        msg = _build_user_message(sample_segment, ctx_before, [])
        assert "Previous sentence here." in msg
        assert "preceding segments" in msg.lower()

    def test_includes_context_after(self, sample_segment):
        ctx_after = [
            Segment(id="ctx_1", start_ms=6000, end_ms=7000, text="Next sentence here.")
        ]
        msg = _build_user_message(sample_segment, [], ctx_after)
        assert "Next sentence here." in msg
        assert "following segments" in msg.lower()

    def test_includes_glossary(self, sample_segment):
        glossary = {"deploy": "fazer deploy", "application": "aplicação"}
        msg = _build_user_message(sample_segment, [], [], glossary)
        assert "deploy -> fazer deploy" in msg
        assert "application -> aplicação" in msg
        assert "GLOSSARY" in msg

    def test_no_glossary_section_when_none(self, sample_segment):
        msg = _build_user_message(sample_segment, [], [], None)
        assert "GLOSSARY" not in msg

    def test_no_glossary_section_when_empty(self, sample_segment):
        msg = _build_user_message(sample_segment, [], [], {})
        assert "GLOSSARY" not in msg


class TestGPT4oTranslate:
    """Tests for the translate method."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_successful_translation(self, provider, sample_segment, context_segments):
        """Test successful translation returns new segment with translated text."""
        ctx_before, ctx_after = context_segments

        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=_mock_openai_response(
                "Neste tutorial, vamos aprender como fazer deploy de uma aplicação "
                "containerizada usando Docker."
            )
        )

        result = await provider.translate(sample_segment, ctx_before, ctx_after)

        assert result.id == sample_segment.id
        assert result.start_ms == sample_segment.start_ms
        assert result.end_ms == sample_segment.end_ms
        assert result.speaker == sample_segment.speaker
        assert result.confidence == sample_segment.confidence
        assert "Docker" in result.text
        assert result.text != sample_segment.text

    @pytest.mark.asyncio
    @respx.mock
    async def test_preserves_segment_structure(self, provider, sample_segment):
        """Translation preserves id, start_ms, end_ms, speaker fields."""
        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=_mock_openai_response("Texto traduzido aqui.")
        )

        result = await provider.translate(sample_segment, [], [])

        assert result.id == sample_segment.id
        assert result.start_ms == sample_segment.start_ms
        assert result.end_ms == sample_segment.end_ms
        assert result.speaker == sample_segment.speaker

    @pytest.mark.asyncio
    async def test_technical_only_segment_returned_unchanged(self, provider):
        """Segment with only technical terms is returned unchanged without API call."""
        technical_segment = Segment(
            id="seg_tech",
            start_ms=0,
            end_ms=2000,
            text="git push --force origin main",
            speaker="narrator",
        )

        # No mock needed — should not make API call
        result = await provider.translate(technical_segment, [], [])

        assert result.text == technical_segment.text
        assert result.id == technical_segment.id
        assert result.start_ms == technical_segment.start_ms
        assert result.end_ms == technical_segment.end_ms

    @pytest.mark.asyncio
    @respx.mock
    async def test_uses_glossary_in_request(self, provider, sample_segment):
        """Glossary is included in the API request message."""
        glossary = {"deploy": "implantar", "application": "aplicação"}

        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=_mock_openai_response("Texto traduzido.")
        )

        await provider.translate(sample_segment, [], [], glossary=glossary)

        # Verify the request body contains glossary terms
        request_body = json.loads(route.calls[0].request.content)
        user_msg = request_body["messages"][1]["content"]
        assert "deploy -> implantar" in user_msg
        assert "application -> aplicação" in user_msg

    @pytest.mark.asyncio
    @respx.mock
    async def test_limits_context_to_max_configured(self, provider, sample_segment):
        """Context is limited to max_context_segments from config."""
        # Create more segments than the max (3)
        many_before = [
            Segment(id=f"b_{i}", start_ms=i * 100, end_ms=(i + 1) * 100, text=f"Before {i}")
            for i in range(5)
        ]
        many_after = [
            Segment(id=f"a_{i}", start_ms=6000 + i * 100, end_ms=6100 + i * 100, text=f"After {i}")
            for i in range(5)
        ]

        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=_mock_openai_response("Tradução.")
        )

        await provider.translate(sample_segment, many_before, many_after)

        request_body = json.loads(route.calls[0].request.content)
        user_msg = request_body["messages"][1]["content"]

        # Should contain only the last 3 before segments (indices 2, 3, 4)
        assert "Before 2" in user_msg
        assert "Before 3" in user_msg
        assert "Before 4" in user_msg
        assert "Before 0" not in user_msg
        assert "Before 1" not in user_msg

        # Should contain only the first 3 after segments (indices 0, 1, 2)
        assert "After 0" in user_msg
        assert "After 1" in user_msg
        assert "After 2" in user_msg
        assert "After 3" not in user_msg

    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_correct_api_params(self, provider, sample_segment):
        """Verifies correct model, temperature, and auth header are sent."""
        route = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=_mock_openai_response("Tradução.")
        )

        await provider.translate(sample_segment, [], [])

        request = route.calls[0].request
        assert request.headers["Authorization"] == "Bearer test-api-key-123"
        assert request.headers["Content-Type"] == "application/json"

        body = json.loads(request.content)
        assert body["model"] == "gpt-4o"
        assert body["temperature"] == 0.3
        assert len(body["messages"]) == 2
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["role"] == "user"

    @pytest.mark.asyncio
    @respx.mock
    async def test_retries_on_transient_error(self, provider, sample_segment):
        """Retries on HTTP 500 and succeeds on second attempt."""
        respx.post("https://api.openai.com/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(500, json={"error": "Internal server error"}),
                _mock_openai_response("Tradução com sucesso."),
            ]
        )

        result = await provider.translate(sample_segment, [], [])
        assert result.text == "Tradução com sucesso."

    @pytest.mark.asyncio
    @respx.mock
    async def test_raises_on_non_transient_error(self, provider, sample_segment):
        """Raises immediately on HTTP 401 without retry."""
        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": "Unauthorized"})
        )

        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await provider.translate(sample_segment, [], [])

        assert exc_info.value.response.status_code == 401

    @pytest.mark.asyncio
    @respx.mock
    async def test_raises_after_all_retries_exhausted(self, provider, sample_segment):
        """Raises after 3 failed attempts with transient errors."""
        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(503, json={"error": "Service unavailable"})
        )

        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await provider.translate(sample_segment, [], [])

        assert exc_info.value.response.status_code == 503

    @pytest.mark.asyncio
    @respx.mock
    async def test_empty_context_works(self, provider, sample_segment):
        """Translation works with no context segments."""
        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=_mock_openai_response("Tradução sem contexto.")
        )

        result = await provider.translate(sample_segment, [], [])
        assert result.text == "Tradução sem contexto."

    @pytest.mark.asyncio
    @respx.mock
    async def test_strips_whitespace_from_response(self, provider, sample_segment):
        """Leading/trailing whitespace in API response is stripped."""
        respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=_mock_openai_response("  Texto traduzido com espaços.  \n")
        )

        result = await provider.translate(sample_segment, [], [])
        assert result.text == "Texto traduzido com espaços."

    @pytest.mark.asyncio
    async def test_code_snippet_segment_unchanged(self, provider):
        """Segment with only code is returned unchanged."""
        code_segment = Segment(
            id="seg_code",
            start_ms=0,
            end_ms=3000,
            text="npm install --save-dev typescript",
            speaker=None,
        )

        result = await provider.translate(code_segment, [], [])
        assert result.text == code_segment.text

    @pytest.mark.asyncio
    async def test_dotted_path_segment_unchanged(self, provider):
        """Segment with only dotted paths is returned unchanged."""
        path_segment = Segment(
            id="seg_path",
            start_ms=0,
            end_ms=2000,
            text="src/components/App.tsx",
            speaker=None,
        )

        result = await provider.translate(path_segment, [], [])
        assert result.text == path_segment.text


class TestEstimateCost:
    """Tests for the estimate_cost method."""

    def test_basic_cost_calculation(self, provider):
        """Basic cost calculation with default rates."""
        # 1000 chars -> ~250 tokens
        # Input: 250 * 1.5 = 375 tokens -> 0.375 * 0.0175 = 0.0065625 USD
        # Output: 250 tokens -> 0.25 * 0.07 = 0.0175 USD
        # Total USD: 0.0240625 -> BRL: 0.0240625 * 5.50 = 0.13234375
        cost = provider.estimate_cost(1000)
        assert cost > 0
        assert isinstance(cost, float)

    def test_zero_chars_returns_zero(self, provider):
        """Zero characters should return zero cost."""
        cost = provider.estimate_cost(0)
        assert cost == 0.0

    def test_cost_scales_with_input(self, provider):
        """Cost increases proportionally with character count."""
        cost_1k = provider.estimate_cost(1000)
        cost_2k = provider.estimate_cost(2000)
        assert cost_2k == pytest.approx(cost_1k * 2, rel=0.01)

    def test_cost_uses_configured_rates(self):
        """Cost calculation uses the configured rates."""
        custom_rates = CostRates(
            gpt4o_per_1k_input_tokens=0.05,
            gpt4o_per_1k_output_tokens=0.15,
            usd_to_brl=6.0,
        )
        config = TranslationConfig(name="gpt4o", api_key="key")
        provider = GPT4oTranslationProvider(config=config, cost_rates=custom_rates)

        # 400 chars -> 100 tokens
        # Input: 100 * 1.5 = 150 tokens -> 0.15 * 0.05 = 0.0075 USD
        # Output: 100 tokens -> 0.1 * 0.15 = 0.015 USD
        # Total USD: 0.0225 -> BRL: 0.0225 * 6.0 = 0.135
        cost = provider.estimate_cost(400)
        assert cost == pytest.approx(0.135, rel=0.01)

    def test_cost_returns_brl(self, provider):
        """Returned cost is in BRL (multiplied by usd_to_brl rate)."""
        # With default 5.50 usd_to_brl rate, cost should be > USD equivalent
        cost = provider.estimate_cost(1000)
        # Rough check: should be more than a fraction of a cent
        assert cost > 0.01


class TestProviderInit:
    """Tests for provider initialization."""

    def test_creates_with_config(self, translation_config, cost_rates):
        """Provider initializes with given config."""
        provider = GPT4oTranslationProvider(
            config=translation_config,
            cost_rates=cost_rates,
        )
        assert provider.config == translation_config
        assert provider.cost_rates == cost_rates

    def test_default_retry_policy(self, translation_config, cost_rates):
        """Provider creates default retry policy when none provided."""
        provider = GPT4oTranslationProvider(
            config=translation_config,
            cost_rates=cost_rates,
        )
        assert provider.retry_policy is not None
        assert provider.retry_policy.max_attempts == 3

    def test_custom_retry_policy(self, translation_config, cost_rates):
        """Provider accepts custom retry policy."""
        custom_policy = RetryPolicy(max_attempts=5, base_delay=1.0)
        provider = GPT4oTranslationProvider(
            config=translation_config,
            cost_rates=cost_rates,
            retry_policy=custom_policy,
        )
        assert provider.retry_policy.max_attempts == 5
