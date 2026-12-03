import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3


class LLMClientError(Exception):
    """Raised when the chat completion endpoint returns a non-retryable HTTP error."""


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
    api_key: str | None = None,
    url: str | None = None,
    return_meta: bool = False,
):
    """Send chat messages to mock_llm or a live OpenAI-compatible endpoint with 429 retry."""
    mode = os.getenv("LLM_MODE", "mock").lower()
    if api_key is None:
        api_key = os.getenv("LLM_API_KEY", "test-key")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if mode == "live":
        target_url = url or os.getenv("LLM_API_URL", "https://openai.com")
        post_fn = requests.post
    else:
        target_url = url or mock_llm.URL
        post_fn = mock_llm.post

    retries_used = 0
    for attempt in range(MAX_RETRIES + 1):
        response = post_fn(target_url, headers=headers, json=payload)
        status = response.status_code

        if status == 200:
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "stop")
            if finish_reason == "length":
                print(f"[WARNING] Response truncated (finish_reason='length', max_tokens={max_tokens}).")
            if return_meta:
                return text, {"finish_reason": finish_reason, "retries": retries_used}
            return text

        if status == 429:
            if attempt < MAX_RETRIES:
                time.sleep(BASE_DELAY * (2**attempt))
                retries_used += 1
                continue
            raise LLMClientError(f"Rate limit (429) persisted after {MAX_RETRIES} retries.")

        if status in (400, 401, 404):
            raise LLMClientError(f"Non-retryable client error {status}: {response.text}")

        raise LLMClientError(f"Unexpected HTTP status {status}: {response.text}")
