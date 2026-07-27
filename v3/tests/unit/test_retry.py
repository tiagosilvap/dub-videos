"""Unit tests for the retry module."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from dubbing.config import RetryConfig
from dubbing.utils.retry import RetryPolicy


@pytest.fixture
def default_policy():
    """Default retry policy with standard settings."""
    return RetryPolicy(max_attempts=3, base_delay=2.0, transient_codes=(429, 500, 502, 503))


def _make_response(status_code: int, headers: dict | None = None) -> httpx.Response:
    """Create a mock httpx.Response for testing."""
    request = httpx.Request("GET", "https://api.example.com/test")
    response = httpx.Response(
        status_code=status_code,
        request=request,
        headers=headers or {},
    )
    return response


def _make_http_status_error(status_code: int, headers: dict | None = None) -> httpx.HTTPStatusError:
    """Create an HTTPStatusError for testing."""
    response = _make_response(status_code, headers)
    return httpx.HTTPStatusError(
        f"HTTP {status_code}",
        request=response.request,
        response=response,
    )


class TestRetryPolicyInit:
    def test_default_values(self):
        policy = RetryPolicy()
        assert policy.max_attempts == 3
        assert policy.base_delay == 2.0
        assert policy.transient_codes == (429, 500, 502, 503)

    def test_custom_values(self):
        policy = RetryPolicy(max_attempts=5, base_delay=1.0, transient_codes=(500,))
        assert policy.max_attempts == 5
        assert policy.base_delay == 1.0
        assert policy.transient_codes == (500,)

    def test_from_config(self):
        config = RetryConfig(
            max_attempts=4,
            base_delay_seconds=3,
            transient_status_codes=[429, 500],
        )
        policy = RetryPolicy.from_config(config)
        assert policy.max_attempts == 4
        assert policy.base_delay == 3.0
        assert policy.transient_codes == (429, 500)


class TestRetryPolicyExecute:
    @pytest.mark.asyncio
    async def test_success_on_first_attempt(self, default_policy):
        """Operation succeeds on first try, no retries needed."""
        operation = AsyncMock(return_value="success")
        result = await default_policy.execute(operation, "arg1", key="val")
        assert result == "success"
        operation.assert_called_once_with("arg1", key="val")

    @pytest.mark.asyncio
    async def test_success_after_transient_error(self, default_policy):
        """Operation succeeds after a transient error."""
        error = _make_http_status_error(500)
        operation = AsyncMock(side_effect=[error, "success"])

        with patch("dubbing.utils.retry.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            result = await default_policy.execute(operation)

        assert result == "success"
        assert operation.call_count == 2
        mock_sleep.assert_called_once()

    @pytest.mark.asyncio
    async def test_all_retries_exhausted(self, default_policy):
        """Raises last error when all retries are exhausted."""
        error = _make_http_status_error(503)
        operation = AsyncMock(side_effect=[error, error, error])

        with patch("dubbing.utils.retry.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await default_policy.execute(operation)

        assert exc_info.value.response.status_code == 503
        assert operation.call_count == 3

    @pytest.mark.asyncio
    async def test_non_transient_error_not_retried(self, default_policy):
        """Non-transient errors (e.g., 401) are raised immediately without retry."""
        error = _make_http_status_error(401)
        operation = AsyncMock(side_effect=error)

        with patch("dubbing.utils.retry.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await default_policy.execute(operation)

        assert exc_info.value.response.status_code == 401
        assert operation.call_count == 1
        mock_sleep.assert_not_called()

    @pytest.mark.asyncio
    async def test_404_not_retried(self, default_policy):
        """HTTP 404 is not retried (not in transient codes)."""
        error = _make_http_status_error(404)
        operation = AsyncMock(side_effect=error)

        with patch("dubbing.utils.retry.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            with pytest.raises(httpx.HTTPStatusError):
                await default_policy.execute(operation)

        assert operation.call_count == 1
        mock_sleep.assert_not_called()

    @pytest.mark.asyncio
    async def test_429_is_retried(self, default_policy):
        """HTTP 429 (rate limited) triggers retry."""
        error = _make_http_status_error(429)
        operation = AsyncMock(side_effect=[error, "ok"])

        with patch("dubbing.utils.retry.asyncio.sleep", new_callable=AsyncMock):
            result = await default_policy.execute(operation)

        assert result == "ok"
        assert operation.call_count == 2


class TestRetryPolicyDelay:
    def test_exponential_backoff(self, default_policy):
        """Delay follows exponential backoff: 2, 4, 8."""
        response = _make_response(500)
        assert default_policy._calculate_delay(0, response) == 2.0
        assert default_policy._calculate_delay(1, response) == 4.0
        assert default_policy._calculate_delay(2, response) == 8.0

    def test_retry_after_header_honored(self, default_policy):
        """Retry-After header value is used when present."""
        response = _make_response(429, headers={"Retry-After": "10"})
        delay = default_policy._calculate_delay(0, response)
        assert delay == 10.0

    def test_retry_after_minimum_is_base_delay(self, default_policy):
        """Retry-After value uses base_delay as minimum."""
        response = _make_response(429, headers={"Retry-After": "1"})
        delay = default_policy._calculate_delay(0, response)
        assert delay == 2.0  # base_delay is 2.0

    def test_retry_after_invalid_value_falls_back(self, default_policy):
        """Invalid Retry-After value falls back to exponential backoff."""
        response = _make_response(429, headers={"Retry-After": "invalid"})
        delay = default_policy._calculate_delay(0, response)
        assert delay == 2.0  # Falls back to base_delay * 2^0

    @pytest.mark.asyncio
    async def test_delays_are_applied_between_retries(self):
        """Verify correct delays are used between retry attempts."""
        policy = RetryPolicy(max_attempts=3, base_delay=2.0)
        error = _make_http_status_error(500)
        operation = AsyncMock(side_effect=[error, error, "success"])

        sleep_calls = []

        async def mock_sleep(delay):
            sleep_calls.append(delay)

        with patch("dubbing.utils.retry.asyncio.sleep", side_effect=mock_sleep):
            await policy.execute(operation)

        assert sleep_calls == [2.0, 4.0]
