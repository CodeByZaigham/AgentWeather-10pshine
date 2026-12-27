"""Groq LLM access through the LangChain ecosystem, with call logging.

Each call is a LangChain runnable chain, built per model:

    budget_guard | ChatPromptTemplate | ChatGroq | OutputParser | validate_output
        .with_retry(...)            # transient errors and unusable output: try the same model again
    chain_model_1.with_fallbacks([chain_model_2, chain_model_3])
                                    # rate limit / outage / bad output: move to the next model

If every model fails, `invoke()` returns `LLMResult(ok=False, ...)` and the calling agent
writes its deterministic template. `invoke()` never raises.

Logging: an `AttemptLogger` callback handler attached to the call writes ONE row to
`karachi_agent_calls` per attempt (prompt, response, latency, status) and one row to
`karachi_agent_failures` per failed attempt, which is what the dashboard's "failed
agent calls" panel reads. Authentication errors are not in the fallback list, so a bad
key stops the chain at once instead of failing three times.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from uuid import UUID

import groq
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_groq import ChatGroq

from src.agents import config
from src.agents.store import LedgerStore, new_id, utcnow

logger = logging.getLogger(__name__)

MAX_LOGGED_CHARS = 6000
VALIDATE_STEP = "validate_output"

Validator = Callable[[Any], "tuple[bool, str]"]


class InvalidOutput(Exception):
    """The model answered, but the answer is empty or fails the agent's checks."""

    def __init__(self, reason: str, status: str = "invalid_output"):
        super().__init__(reason)
        self.status = status


class LLMBudgetExceeded(Exception):
    """The total time allowed for one call (all models and retries) is used up."""


# Same model again: transient problems and unusable output. A 429 is NOT retried on the same
# model, because Groq rate limits are per model; the next model in the chain is the better answer.
RETRYABLE = (groq.APIConnectionError, groq.InternalServerError, InvalidOutput, OutputParserException)
# Move to the next model. AuthenticationError / PermissionDeniedError are deliberately absent:
# another model cannot fix a bad key, so those stop the chain immediately.
FALLBACK_ON = (
    groq.RateLimitError,
    groq.APIConnectionError,
    groq.InternalServerError,
    groq.NotFoundError,
    groq.BadRequestError,
    groq.UnprocessableEntityError,
    groq.ConflictError,
    groq.APIResponseValidationError,
    InvalidOutput,
    OutputParserException,
)


def classify(error: BaseException) -> str:
    """Short status string stored in the log tables."""
    if isinstance(error, InvalidOutput):
        return error.status
    if isinstance(error, OutputParserException):
        return "invalid_output"
    if isinstance(error, (groq.AuthenticationError, groq.PermissionDeniedError)):
        return "auth_error"
    if isinstance(error, groq.RateLimitError):
        return "rate_limited"
    if isinstance(error, groq.APITimeoutError):
        return "timeout"
    if isinstance(error, groq.APIConnectionError):
        return "connection_error"
    if isinstance(error, groq.NotFoundError):
        return "model_unavailable"
    if isinstance(error, (groq.BadRequestError, groq.UnprocessableEntityError, groq.ConflictError)):
        return "bad_request"
    if isinstance(error, groq.APIStatusError):
        return "server_error"
    if isinstance(error, groq.APIResponseValidationError):
        return "malformed_response"
    if isinstance(error, LLMBudgetExceeded):
        return "budget_exhausted"
    return "error"


def _error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {str(error)[:300]}"


@dataclass
class LLMResult:
    ok: bool
    value: Any = None          # parsed output (str for text, dict for JSON)
    text: str = ""             # raw text the model returned
    model: str = ""
    status: str = ""
    error: str = ""
    attempts: int = 0


@dataclass
class _Attempt:
    model: str
    number: int
    prompt: str
    begun: float
    text: str = ""
    latency_ms: int = 0


