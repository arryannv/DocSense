import os
from pypdf import PdfReader
# NOTE: Removed the problematic import: 
# from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_text_simple(text: str) -> list[str]:
    """
    Splits the input text into chunks using simple Python logic, 
    mimicking the recursive splitter structure for stability.
    """
    if not text:
        return []

    # Parameters mirroring the original configuration
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 100
    
    chunks = []
    current_index = 0
    
    # Simple sliding window chunking
    while current_index < len(text):
        # Determine the end of the current chunk
        end_index = min(current_index + CHUNK_SIZE, len(text))
        chunk = text[current_index:end_index].strip()
        
        if chunk:
            chunks.append(chunk)
            
        # Move the index back by the overlap for the next chunk
        current_index += (CHUNK_SIZE - CHUNK_OVERLAP)
        
    return chunks

def extract_text_from_pdf(file_path: str) -> str:
    """Extracts text from a PDF file."""
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        print(f"Error reading PDF file {file_path}: {e}")
        return ""

def extract_and_chunk_file(file_path: str, file_type: str) -> list[str]:
    """
    Main processing function to handle different file types.
    """
    if file_type == "document":
        text = extract_text_from_pdf(file_path)
        # Use the stable, internal chunking function
        return chunk_text_simple(text)
    
    elif file_type == "audio":
        print(f"--- WARNING: Audio processing for {file_path} is a placeholder. ---")
        return []
        
    else:
        print(f"Unsupported file type for processing: {file_type}")
        return []