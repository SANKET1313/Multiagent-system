"""Retry and exponential backoff service for transient provider failures."""

from __future__ import annotations

import asyncio
import random
from typing import Awaitable, Callable

from app.models.schemas import ProviderResponse


class RetryService:
    """Executes async provider calls with bounded retries and exponential backoff."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        base_delay_seconds: float = 0.25,
        max_delay_seconds: float = 2.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self._sleep = sleep_fn

    def compute_delay(self, attempt_index: int) -> float:
        raw = self.base_delay_seconds * (2 ** attempt_index)
        jitter = random.uniform(0.0, 0.1 * raw) if raw > 0 else 0.0
        return min(self.max_delay_seconds, raw + jitter)

    async def execute_with_retry(
        self,
        operation: Callable[[], Awaitable[ProviderResponse]],
    ) -> tuple[ProviderResponse, int]:
        """Execute operation up to 1 + max_retries times, returning (last_response, retry_count)."""
        retry_count = 0
        last_response: ProviderResponse | None = None

        for attempt in range(self.max_retries + 1):
            response = await operation()
            last_response = response
            if response.success:
                return response, retry_count
            if not response.retryable or attempt >= self.max_retries:
                return response, retry_count
            retry_count += 1
            delay = self.compute_delay(attempt)
            if delay > 0:
                await self._sleep(delay)

        assert last_response is not None
        return last_response, retry_count
