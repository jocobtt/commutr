FROM registry.access.redhat.com/ubi9/python-312-minimal:latest

# Basic single-container Dockerfile
# Includes both Python and Node.js for MCP server
# Simple, straightforward, ~800MB-1GB

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

USER root

# Install build tools and Node.js
RUN microdnf update -y && \
    microdnf install -y gcc gcc-c++ && \
    microdnf clean all && \
    rm -rf /var/cache/microdnf

# Install Node.js 20 for MCP server
RUN curl -fsSL https://rpm.nodesource.com/setup_20.x | bash - && \
    microdnf install -y nodejs && \
    microdnf clean all && \
    rm -rf /var/cache/microdnf && \
    node --version && \
    npm --version

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.7.21 /uv /uvx /bin/

# Create non-root user
RUN groupadd -r -g 1500 appuser && \
    useradd -r -u 1500 -g appuser -m -d /home/appuser -s /sbin/nologin appuser

WORKDIR /app

# Copy Python dependency files (for better layer caching)
COPY ./pyproject.toml ./uv.lock ./

# Install Python dependencies
ENV UV_CACHE_DIR="/tmp/uv-cache"
RUN --mount=type=cache,target=/tmp/uv-cache \
    uv sync --locked --no-editable

# Copy application files
COPY ./src ./src

# Create logs directory with proper permissions
RUN mkdir -p /app/logs && \
    chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

ENV PATH="/app/.venv/bin:$PATH" \
    USER="appuser" \
    PYTHONPATH="/app"

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Run the API server
CMD ["python", "src/main.py"]
