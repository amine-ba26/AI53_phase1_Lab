
FROM python:3.12-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

# Configure the Python environment
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /workspace

# Copy project files
COPY . .

# Install dependencies from the existing lock file
RUN uv sync --locked

# Run environment verification
CMD ["uv", "run", "--locked", "python", "scripts/check_environment.py"]
