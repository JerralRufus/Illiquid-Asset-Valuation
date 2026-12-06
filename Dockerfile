    FROM python:3.11-slim

WORKDIR /app

# Install OpenMP runtime required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md Makefile ./

RUN mkdir -p /app/artifacts

CMD ["sh", "-c", "pytest -v && python -m src.pipeline"]