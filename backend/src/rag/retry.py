"""
Retry policy for calls to OpenAI, Groq (via litellm) and Chroma Cloud.

Only failures that can succeed on a second try are retried: the network dropping, timeouts,
rate limits (429) and server errors (5xx). A rejected key or a bad request fails at once, so a
chat doesn't spend its 120s Lambda budget waiting on an error that will never clear. Chroma's
own errors are never retried: it has reported a rejected key as an internal error.
"""

import httpx
import openai
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential


def is_transient(exc: BaseException) -> bool:
    """True for errors worth retrying. litellm's exceptions subclass openai's."""
    if isinstance(exc, (httpx.TransportError, openai.APIConnectionError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


# 3 attempts, waiting 1s then 2s: a few seconds at most, well inside one chat.
retry_transient = retry(
    retry=retry_if_exception(is_transient),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
