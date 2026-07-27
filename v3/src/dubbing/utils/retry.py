"""Retry policy with exponential backoff.

Implements retry logic for transient HTTP errors with configurable
maximum attempts, base delay, and transient status codes.
Supports Retry-After header for rate-limited responses.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Coroutine

import httpx

from dubbing.config import RetryConfig

logger = logging.getLogger(__name__)


class RetryPolicy:
    """Retry policy with exponential backoff for transient HTTP failures.

    Retries operations that fail with transient HTTP status codes (429, 500, 502, 503)
    up to a configurable number of attempts with exponential backoff delays.
    Honors the Retry-After header when present on 429 responses.

    Attributes:
        max_attempts: Maximum number of attempts (including the initial one).
        base_delay: Base delay in seconds for exponential backoff.
        transient_codes: Tuple of HTTP status codes considered transient.
    """

    def __init__(
        self,
        max_attempts: int = 3,
        base_delay: float = 2.0,
        transient_codes: tuple[int, ...] = (429, 500, 502, 503),
    ):
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.transient_codes = transient_codes

    @classmethod
    def from_config(cls, config: RetryConfig) -> "RetryPolicy":
        """Create a RetryPolicy from a RetryConfig instance."""
        return cls(
            max_attempts=config.max_attempts,
            base_delay=float(config.base_delay_seconds),
            transient_codes=tuple(config.transient_status_codes),
        )

    async def execute(
        self,
        operation: Callable[..., Coroutine[Any, Any, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute an async operation with retry on transient failures.

        Args:
            operation: Async callable to execute.
            *args: Positional arguments passed to the operation.
            **kwargs: Keyword arguments passed to the operation.

        Returns:
            The result of the operation on success.

        Raises:
            httpx.HTTPStatusError: If all retry attempts are exhausted for transient
                errors, or immediately for non-transient errors.
        """
        last_error: httpx.HTTPStatusError | None = None

        for attempt in range(self.max_attempts):
            try:
                return await operation(*args, **kwargs)
            except httpx.HTTPStatusError as e:
                if e.response.status_code not in self.transient_codes:
                    raise  # Non-transient: fail immediately

                last_error = e
                delay = self._calculate_delay(attempt, e.response)

                logger.warning(
                    "Transient error (HTTP %d) on attempt %d/%d. "
                    "Retrying in %.1fs...",
                    e.response.status_code,
                    attempt + 1,
                    self.max_attempts,
                    delay,
                )

                await asyncio.sleep(delay)

        # All retries exhausted
        assert last_error is not None
        raise last_error

    def _calculate_delay(self, attempt: int, response: httpx.Response) -> float:
        """Calculate delay before the next retry attempt.

        Honors the Retry-After header if present (Req 13.2).
        Otherwise uses exponential backoff: base_delay * 2^attempt.

        Args:
            attempt: Zero-based attempt index (0 = first retry delay).
            response: The HTTP response that triggered the retry.

        Returns:
            Delay in seconds before the next retry.
        """
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                retry_after_seconds = float(retry_after)
                return max(retry_after_seconds, self.base_delay)
            except (ValueError, TypeError):
                pass

        # Exponential backoff: 2s, 4s, 8s (for base_delay=2)
        return self.base_delay * (2**attempt)
