"""Offline tests for the agent layer: no Hopsworks, no network, no real LLM.

Run with:   pytest tests/test_agent_layer.py -q
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

from src.agents import config
from src.agents.alert_rules import evaluate_hazards, heat_index_celsius
from src.agents.drift import data_drift_events, model_drift_events, population_stability_index
from src.agents.forecasting import make_forecast
from src.agents.graph import run_graph
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.agents.llm import LLMClient
from src.agents.state import Deps
from src.agents.store import LedgerStore, coerce, utcnow

NOW = pd.Timestamp("2026-12-23 20:30")  # 01:30 Karachi time: before the 06:00 daily report


