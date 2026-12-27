# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml ./
COPY src ./src

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --prefer-binary .


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

RUN groupadd --system loopguard \
    && useradd --system --gid loopguard --create-home --home-dir /app loopguard \
    && mkdir -p /app/data

COPY --from=builder /opt/venv /opt/venv
COPY demo ./demo

RUN chown -R loopguard:loopguard /app

USER loopguard

EXPOSE 8787

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=3)"

CMD ["loopguard", "proxy", "--host", "0.0.0.0", "--port", "8787", "--db", "/app/data/loopguard.db"]
