FROM python:3.12-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY configs/ configs/
COPY scripts/ scripts/
COPY src/ src/

RUN pip install --no-cache-dir -e . --no-deps

EXPOSE 8200

CMD ["uvicorn", "argus_vision.api.main:app", "--host", "0.0.0.0", "--port", "8200"]
