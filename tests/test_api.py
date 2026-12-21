import sys
import os
from fastapi.testclient import TestClient

# Add 'backend' folder to Python path so it can find 'app.main'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../backend")))

from app.main import app
from app.pdf_processor import split_text_into_chunks

client = TestClient(app)

# Test 1: Check if the server health endpoint returns 200 OK
def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "online", "service": "DocuMind AI Backend"}

# Test 2: Check if text chunking logic works properly
def test_text_chunking():
    sample_text = "Python is great. " * 100
    chunks = split_text_into_chunks(sample_text)
    assert len(chunks) > 1
    assert isinstance(chunks, list)

# Test 3: Check if empty question is properly rejected (Error Handling)
def test_empty_question_rejected():
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400
