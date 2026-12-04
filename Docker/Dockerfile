# Base image
FROM python:3.11-slim

# Set working directory and Python runtime flags
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Copy requirements and install dependencies
COPY Requirements/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, schemas, static UI, and model bundle
COPY . .

# Expose port
EXPOSE 8000

# Start FastAPI application
CMD ["sh", "-c", "uvicorn Api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

