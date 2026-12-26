# 🧠 DocuMind — End-to-End Automated AI Document Assistant (RAG + MLOps)

[![CI/CD Pipeline](https://github.com)](https://github.com)
[![Python 3.11](https://shields.io)](https://python.org)
[![FastAPI](https://shields.io)](https://tiangolo.com)
[![Docker](https://shields.io)](https://docker.com)

**DocuMind** is a commercial-grade, mobile-responsive **Retrieval-Augmented Generation (RAG)** AI assistant built with an end-to-end automated **MLOps & CI/CD pipeline**. Users can upload PDF documents and ask natural-language questions to receive accurate, context-grounded answers with source verification—zero hallucinations.

🌐 **Live Demo:** [https://onrender.com](https://onrender.com)  
*(Note: Hosted on Render Free Tier; initial cold start may take ~40 seconds after inactivity.)*

---

## 🏗️ System Architecture & CI/CD Workflow

```text
[User / Mobile Browser]
         │
         ▼
[FastAPI Web Server + Responsive Dark UI]
         │
         ├──► POST /upload ──► PyPDF Extraction ──► Recursive Chunking ──► FastEmbed (ONNX) ──► ChromaDB
         │
         └──► POST /ask    ──► Semantic Search (Top-K) ──► Prompt Guardrails ──► Groq LLM ──► Verified Answer
```

### Automated DevOps / MLOps Pipeline (`GitHub Actions`)
```text
git push (main) ──► [1. Pytest Unit Tests] ──► [2. Docker Build & Push to Docker Hub] ──► [3. Auto-Deploy to Render]
```

---

## ✨ Key Features

- **Context-Grounded RAG Engine:** Strictly answers from uploaded document chunks (`k=5` similarity search) and explicitly declines out-of-context queries to prevent AI hallucinations.
- **Ultra-Low Memory Footprint (~50 MB RAM):** Replaces heavy PyTorch dependencies with ONNX-based **FastEmbed (`BAAI/bge-small-en-v1.5`)**, enabling smooth deployment on constrained 512 MB cloud instances.
- **Session Document Isolation:** Automatically resets previous vector indices upon new PDF upload to prevent cross-document data leakage.
- **Mobile-First Commercial UI:** Lightweight, responsive dark-mode interface built with Tailwind CSS, served directly via FastAPI for single-container efficiency.
- **End-to-End CI/CD Automation:** Every push to `main` triggers automated `pytest` validation, builds a lightweight `python:3.11-slim` Docker image, pushes it to Docker Hub, and triggers zero-downtime cloud deployment.

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **AI & RAG Pipeline** | LangChain, Groq API (`openai/gpt-oss-120b`), PyPDF |
| **Embeddings & Vector DB** | FastEmbed (ONNX), ChromaDB |
| **Frontend UI** | HTML5, Tailwind CSS, Vanilla JavaScript |
| **Testing & QA** | Pytest, FastAPI TestClient, HTTPX |
| **DevOps & Cloud** | Docker, Docker Hub, GitHub Actions, Render Cloud |

---

## 📂 Project Structure

```text
DocuMind/
├── .github/
│   └── workflows/
│       └── deploy.yml          # Automated CI/CD pipeline (Test -> Build -> Deploy)
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI endpoints (/health, /upload, /ask, /)
│   │   ├── pdf_processor.py    # PDF text extraction & recursive chunking
│   │   ├── vector_store.py     # Custom FastEmbed wrapper & ChromaDB operations
│   │   └── rag_engine.py       # Prompt engineering & Groq LLM chain
│   └── requirements.txt        # Production & testing dependencies
├── frontend/
│   └── index.html              # Mobile-first responsive chat interface
├── tests/
│   └── test_api.py             # Automated unit & integration tests
├── Dockerfile                  # Production container specification
├── .dockerignore
└── .gitignore
```

---

## 🚀 Local Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com
cd DocuMind
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r backend/requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run Automated Tests
```bash
pytest
```

### 5. Start the Application
```bash
uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000` in your browser (or `http://127.0.0` for interactive Swagger API documentation).

---

## 🐳 Run with Docker

```bash
docker build -t documind-app .
docker run -d -p 8000:8000 --env-file .env --name documind-container documind-app
```

---

## 👨‍💻 Author

**Avdhut Thorat**  
B.Sc. Computer Science — Final Year Project  
GitHub: [@AvdhutThorat1512](https://github.com)
