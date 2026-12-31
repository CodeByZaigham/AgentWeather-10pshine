"""Team notification and retraining trigger used by the Drift Agent.

Both functions return a short outcome string that the Drift Agent writes into
the drift log's `action` column, and neither raises.

* `notify_team`           posts to a Slack/Discord-compatible webhook if
                          TEAM_WEBHOOK_URL is set and opens a GitHub issue if
                          GITHUB_TOKEN + GITHUB_REPOSITORY are available
                          (the workflow needs `issues: write`).
* `dispatch_retraining`   starts `daily-training.yml` through the GitHub API
                          (the workflow needs `actions: write`). Events created
                          with the built-in GITHUB_TOKEN do not trigger other
                          workflows, EXCEPT workflow_dispatch, which is why this
                          uses dispatch rather than a push or a label.
"""

from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)

TRAINING_WORKFLOW = "daily-training.yml"


def _github_headers() -> dict:
    return {
        "Authorization": f"Bearer {os.getenv('GITHUB_TOKEN', '')}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


