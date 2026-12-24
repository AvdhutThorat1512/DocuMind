from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_chroma import Chroma

# Lightweight ONNX embedding model (~50MB RAM instead of 600MB PyTorch)
embedding_model = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# Directory where the Chroma vector database will be saved locally
DB_DIRECTORY = "./chroma_db"

# 2. Function to save text chunks into the vector database
def save_chunks_to_db(chunks: list[str]):
    vector_db = Chroma.from_texts(
        texts=chunks,
        embedding=embedding_model,
        persist_directory=DB_DIRECTORY
    )
    print("All chunks successfully saved to the vector database!")
    return vector_db

# 3. Function to search for the most relevant chunks based on a user query
def search_similar_chunks(query: str, k: int = 3) -> list[str]:
    vector_db = Chroma(
        persist_directory=DB_DIRECTORY,
        embedding_function=embedding_model
    )
    
    results = vector_db.similarity_search(query, k=k)
    return [doc.page_content for doc in results]

# 4. Testing the connection between pdf_processor.py and vector_store.py
if __name__ == "__main__":
    from pdf_processor import extract_text_from_pdf, split_text_into_chunks
    
    # Step A: Read and split the sample PDF
    text = extract_text_from_pdf("sample.pdf")
    chunks = split_text_into_chunks(text)
    
    # Step B: Save chunks to ChromaDB
    save_chunks_to_db(chunks)
    
    # Step C: Test searching a question
    test_question = "What is the main topic of this document?"
    matched_chunks = search_similar_chunks(test_question)
    print("\nMost relevant chunk found:\n", matched_chunks[0])
