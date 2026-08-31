# TalentGraph AI — local, zero-cost agentic candidate matching.
#
# One-command run:
#   docker compose up --build
# then open http://localhost:7860
#
# Or without Compose:
#   docker build -t talentgraph-ai .
#   docker run --rm -p 7860:7860 -e GROQ_API_KEY=your_key talentgraph-ai

FROM python:3.12-slim

# Install CPU-only PyTorch first so sentence-transformers never pulls the
# multi-GB CUDA build. Keeps the image ~2-3GB instead of 5GB+. The version
# is pinned to match requirements.lock (torch pins to the +cpu wheel there
# too), so the later lock install finds it already satisfied.
RUN pip install --no-cache-dir torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app

# Install the fully-pinned lockfile (generated from requirements.txt — see
# its header for the regenerate command) for reproducible builds. The CPU
# index is passed again so pip can resolve the torch==*.+cpu pin.
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cpu

# App code only — tests/scripts/venv stay out of the image.
COPY app.py .
COPY src/ ./src/
COPY alembic.ini .
COPY alembic/ ./alembic/

# Create a non-root user for running the application.
# The app only needs read access to its own files and write access to
# Qdrant/SQLite data directories (mounted as volumes).
RUN groupadd -r talentgraph && useradd -r -g talentgraph -d /app -s /sbin/nologin talentgraph \
    && chown -R talentgraph:talentgraph /app

# Gradio must bind all interfaces inside the container.
ENV GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

# MiniLM downloads once into this dir; docker-compose.yml persists it in
# a named volume so restarts don't re-download ~90MB.
ENV HF_HOME=/app/.hf-cache

# Database URL for evaluation persistence (SQLite inside container)
ENV DATABASE_URL=sqlite:////app/talentgraph.db

EXPOSE 7860

# Switch to non-root user before running the app.
# Volumes (qdrant_data, talentgraph.db, .hf-cache) must be owned by
# uid 1000 (talentgraph) or mounted with appropriate permissions.
USER talentgraph

# Run Alembic migration on startup, then launch the app.
# If migration fails, the container exits with a non-zero code —
# it does NOT silently start the app without the required schema.
CMD ["sh", "-c", "alembic upgrade head && python app.py"]
