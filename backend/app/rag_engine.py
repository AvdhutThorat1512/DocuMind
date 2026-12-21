import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from app.vector_store import search_similar_chunks

# 1. Load environment variables (GROQ_API_KEY) from .env file
load_dotenv()

# 2. Initialize the LLM (Llama 3.3 70B via Groq)
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)



# 3. Create a strict prompt template to prevent AI hallucinations
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are DocuMind, a professional AI Document Assistant. Answer the user's question strictly using ONLY the provided context. If the answer is not present in the context, clearly say 'I cannot find this information in the provided document.' Do not guess or use outside knowledge."),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
])

# 4. Main function to generate the final answer
def generate_answer(question: str) -> dict:
    # Step A: Retrieve top 3 relevant chunks from ChromaDB
    relevant_chunks = search_similar_chunks(question, k=3)
    
    # Step B: Combine chunks into a single context string
    combined_context = "\n\n---\n\n".join(relevant_chunks)
    
    # Step C: Format the prompt and send it to the LLM
    chain = prompt_template | llm
    response = chain.invoke({
        "context": combined_context,
        "question": question
    })
    
    # Return both the final answer and the source chunks
    return {
        "answer": response.content,
        "sources": relevant_chunks
    }

# 5. Testing the complete RAG Engine
if __name__ == "__main__":
    sample_question = "What are the main features of LegalDesk mentioned in the document?"
    result = generate_answer(sample_question)
    
    print("\n--- AI Answer ---")
    print(result["answer"])
    print("\n--- Sources Used ---")
    print(f"Total chunks used: {len(result['sources'])}")
