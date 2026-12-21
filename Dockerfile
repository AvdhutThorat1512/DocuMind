# 1. Use official lightweight Python 3.11 image
FROM python:3.11-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy requirements first (for faster Docker layer caching)
COPY backend/requirements.txt .

# 4. Install dependencies (CPU-only PyTorch keeps image size small & fast for AWS)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# 5. Copy backend and frontend folders into the container
COPY backend/ ./backend/
COPY frontend/ ./frontend/

# 6. Expose port 8000 for FastAPI
EXPOSE 8000

# 7. Command to start the FastAPI application
CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-8000}"]

