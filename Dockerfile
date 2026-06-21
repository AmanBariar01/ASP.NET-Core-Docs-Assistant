# ============================================================
# Stage 1 — ingest: clone docs + build Chroma index
# ============================================================
FROM python:3.11-slim AS ingest

WORKDIR /build

# Install git for cloning docs
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# Install ingestion deps
COPY ingestion/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source needed for ingestion
COPY ingestion/ ./ingestion/
COPY api/        ./api/
COPY config.yaml ./

# Clone the ASP.NET Core docs repo at build time (shallow = fast)
RUN git clone --depth=1 https://github.com/dotnet/AspNetCore.Docs.git AspNetCore.Docs

# Run ingestion — writes ./chroma_db/
RUN python ingestion/ingest.py --config config.yaml

# ============================================================
# Stage 2 — runtime: lean image with baked-in index
# ============================================================
FROM python:3.11-slim AS runtime

WORKDIR /app

# API deps
COPY api/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# App source
COPY api/        ./api/
COPY frontend/   ./frontend/
COPY config.yaml ./

# Baked Chroma index from ingest stage
COPY --from=ingest /build/chroma_db ./chroma_db

EXPOSE 7860

ENV PYTHONUNBUFFERED=1
ENV CONFIG_PATH=/app/config.yaml

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
