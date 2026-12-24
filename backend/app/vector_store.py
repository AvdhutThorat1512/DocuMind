from fastembed import TextEmbedding
from langchain_chroma import Chroma

# Lightweight wrapper around official FastEmbed (Uses ~50MB RAM, zero langchain-community dependency)
class CustomFastEmbed:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(self.model.embed([text]))[0].tolist()

embedding_model = CustomFastEmbed()
DB_DIRECTORY = "./chroma_db"

def save_chunks_to_db(chunks: list[str]):
    vector_db = Chroma.from_texts(
        texts=chunks,
        embedding=embedding_model,
        persist_directory=DB_DIRECTORY
    )
    print("All chunks successfully saved to the vector database!")
    return vector_db

def search_similar_chunks(query: str, k: int = 3) -> list[str]:
    vector_db = Chroma(
        persist_directory=DB_DIRECTORY,
        embedding_function=embedding_model
    )
    results = vector_db.similarity_search(query, k=k)
    return [doc.page_content for doc in results]
