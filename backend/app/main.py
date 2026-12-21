import os
import shutil
from fastapi.responses import FileResponse

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import our custom modules (Connecting all files together!)
from app.pdf_processor import extract_text_from_pdf, split_text_into_chunks
from app.vector_store import save_chunks_to_db
from app.rag_engine import generate_answer

# 1. Initialize FastAPI application
app = FastAPI(
    title="DocuMind AI API",
    description="Commercial-grade End-to-End Automated AI Document Assistant",
    version="1.0.0"
)

# 2. Enable CORS (Allows mobile & web frontends to talk to this backend safely)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Define data format for incoming questions
class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def serve_frontend():
    return FileResponse("frontend/index.html")


# 4. Endpoint 1: Health Check (Used by DevOps & AWS to monitor server status)
@app.get("/health")
def health_check():
    return {"status": "online", "service": "DocuMind AI Backend"}

# 5. Endpoint 2: Upload & Process PDF Document
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    
    temp_file_path = f"temp_{file.filename}"
    try:
        # Save uploaded file temporarily
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process PDF and save to ChromaDB
        raw_text = extract_text_from_pdf(temp_file_path)
        chunks = split_text_into_chunks(raw_text)
        save_chunks_to_db(chunks)
        
        return {
            "filename": file.filename,
            "total_chunks": len(chunks),
            "message": "Document processed and vectorized successfully!"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the temporary file to save server storage
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

# 6. Endpoint 3: Ask Questions to the Document
@app.post("/ask")
def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    try:
        result = generate_answer(request.question)
        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
