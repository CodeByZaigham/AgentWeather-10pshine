# syntax=docker/dockerfile:1
#
# One Dockerfile, two images (pick one with --target):
#   dashboard : the Streamlit app. Light, read-only, no torch / sklearn.
#   pipeline  : the agents, training and SHAP/LIME. Used by the `agents` and `training` services.
#
#   docker build --target dashboard -t agentweather-dashboard .
#   docker build --target pipeline  -t agentweather-pipeline  .

ARG PYTHON_VERSION=3.14

# ---------------------------------------------------------------- build stage
# Compilers live only here, so a package without a ready-made wheel can still be built
# and the final images stay small (only the finished virtualenv is copied over).
FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build

# --- dashboard packages
FROM builder AS dashboard-deps
COPY dashboard/requirements.txt .
RUN pip install -r requirements.txt

# --- pipeline packages (torch comes from the CPU wheel index: the default one is ~2 GB of CUDA)
FROM builder AS pipeline-deps
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-pipeline.txt .
RUN pip install -r requirements-pipeline.txt

# ---------------------------------------------------------------- runtime base
FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"
# never run as root inside the container
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

# ---------------------------------------------------------------- dashboard image
FROM runtime AS dashboard
COPY --from=dashboard-deps /opt/venv /opt/venv
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser dashboard ./dashboard
COPY --chown=appuser:appuser data/eda ./data/eda
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

# ---------------------------------------------------------------- pipeline image
FROM runtime AS pipeline
# libgomp is the OpenMP runtime that scikit-learn / shap / torch use for multi-threading
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=pipeline-deps /opt/venv /opt/venv
COPY --chown=appuser:appuser src ./src
# log rows that could not be written to Hopsworks are parked here and retried on the next run
RUN mkdir -p data/logs_fallback && chown -R appuser:appuser data
USER appuser
CMD ["python", "-m", "src.agents.run_agents"]
