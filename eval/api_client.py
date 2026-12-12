"""
API client with retry logic and statistics tracking.
"""

import threading
import time
import logging

from openai import OpenAI

import config

logger = logging.getLogger(__name__)


class APIClient:
    def __init__(self):
        if not config.API_BASE_URL:
            raise ValueError("Set LEDGER_API_BASE or pass --api-base before inference.")
        self.client = OpenAI(
            api_key=config.API_KEY,
            base_url=config.API_BASE_URL,
        )
        self._lock = threading.Lock()
        self._total_calls = 0
        self._total_tokens = 0
        self._errors = 0

    def call(
        self,
        model: str,
        system_prompt: str,
        user_content: str,
        temperature: float = 0.1,
        max_tokens: int = 16000,
        timeout: float = 180,
        extra_body: dict = None,
    ) -> str:
        last_exc = None
        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    extra_body=extra_body,
                )
                content = response.choices[0].message.content

                with self._lock:
                    self._total_calls += 1
                    if response.usage:
                        self._total_tokens += response.usage.total_tokens

                return content

            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "API call failed (model=%s, attempt %d/%d): %s",
                    model, attempt, config.MAX_RETRIES, exc
                )
                if attempt < config.MAX_RETRIES:
                    time.sleep(config.RETRY_DELAY * attempt)

        with self._lock:
            self._errors += 1
        raise RuntimeError(
            f"API failed after {config.MAX_RETRIES} attempts (model={model}): {last_exc}"
        )

    @property
    def stats(self):
        with self._lock:
            return {
                "total_calls": self._total_calls,
                "total_tokens": self._total_tokens,
                "errors": self._errors,
            }
