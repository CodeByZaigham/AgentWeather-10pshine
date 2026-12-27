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


