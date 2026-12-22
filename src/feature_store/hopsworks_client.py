"""Shared Hopsworks authentication helpers."""

from __future__ import annotations

import os

import hopsworks
from dotenv import load_dotenv

load_dotenv()


def get_hopsworks_project():
    """Authenticate once and return the Hopsworks project handle."""
    api_key = os.getenv("HOPSWORKS_API_KEY")
    project_name = os.getenv("HOPSWORKS_PROJECT")

    if not api_key or not project_name:
        raise ValueError("Missing HOPSWORKS_API_KEY or HOPSWORKS_PROJECT")

    return hopsworks.login(
        project=project_name,
        api_key_value=api_key,
        engine="python",
    )


def get_feature_store():
    """Return the Feature Store for the configured project."""
    return get_hopsworks_project().get_feature_store()
