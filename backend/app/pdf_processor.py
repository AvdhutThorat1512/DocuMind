from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    full_text = ""
    
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            full_text += page_text + "\n"
            
    return full_text

def split_text_into_chunks(text: str) -> list[str]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    chunks = text_splitter.split_text(text)
    return chunks

if __name__ == "__main__":
    sample_text = extract_text_from_pdf("sample.pdf")
    print(f"Total characters extracted: {len(sample_text)}")
    
    chunks = split_text_into_chunks(sample_text)
    print(f"Total chunks created: {len(chunks)}")
    print("First chunk preview:\n", chunks[0])
