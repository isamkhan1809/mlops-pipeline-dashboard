FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Source code
COPY . .

# Generate dataset
RUN python data/generate_data.py

EXPOSE 8000 8501

# Default: run API server
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
