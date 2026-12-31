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


def notify_team(title: str, body: str) -> str:
    logger.warning("TEAM ALERT: %s\n%s", title, body)
    channels = []
    webhook = os.getenv("TEAM_WEBHOOK_URL")
    if webhook:
        try:
            reply = requests.post(webhook, json={"text": f"*{title}*\n{body}", "content": f"**{title}**\n{body}"}, timeout=15)
            reply.raise_for_status()
            channels.append("webhook")
        except requests.RequestException as exc:
            logger.error("Webhook notification failed: %s", exc)
    repo, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_TOKEN")
    if repo and token:
        try:
            reply = requests.post(
                f"https://api.github.com/repos/{repo}/issues",
                headers=_github_headers(),
                json={"title": title, "body": body, "labels": ["drift"]},
                timeout=15,
            )
            reply.raise_for_status()
            channels.append("github_issue")
        except requests.RequestException as exc:
            logger.error("GitHub issue creation failed: %s", exc)
    return "notified:" + "+".join(channels) if channels else "logged_only"


def dispatch_retraining(reason: str) -> str:
    repo, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_TOKEN")
    if not repo or not token:
        return "retrain_recommended_no_github_credentials"
    try:
        reply = requests.post(
            f"https://api.github.com/repos/{repo}/actions/workflows/{TRAINING_WORKFLOW}/dispatches",
            headers=_github_headers(),
            json={"ref": os.getenv("GITHUB_REF_NAME", "main"), "inputs": {"reason": reason[:200]}},
            timeout=15,
        )
        if reply.status_code == 204:
            return "retraining_triggered"
        return f"retrain_dispatch_failed:HTTP_{reply.status_code}"
    except requests.RequestException as exc:
        return f"retrain_dispatch_failed:{type(exc).__name__}"
