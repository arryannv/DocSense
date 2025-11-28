import os
import time
import logging
import traceback
from celery import Celery
from document_processor import extract_and_chunk_file
# IMPORTANT: get_knowledge_base and EMBEDDING_FUNCTION must be imported
# from db_config. EMBEDDING_FUNCTION is the model used to generate vectors.
from db_config import get_knowledge_base, EMBEDDING_FUNCTION 

# Set up logging for the worker
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# --- CELERY APPLICATION SETUP ---
# Update this broker/backend URL to your external Redis Cloud instance for deployment
app = Celery(
    'twinmind_worker',
    broker='redis://localhost:6379/0', # Update this for deployment
    backend='redis://localhost:6379/0' # Update this for deployment
)

@app.task(bind=True)
def process_file_task(self, file_path: str, file_type: str, user_id: str, original_filename: str):
    """
    Processes the uploaded file, extracts text, chunks it, converts to vectors,
    and indexes them into the managed Pinecone service.
    """
    local_knowledge_base = None
    
    try:
        # 1. Connect to the Pinecone Index (Managed Service)
        local_knowledge_base = get_knowledge_base() # This now returns the Pinecone Index object
        if local_knowledge_base is None:
            raise ConnectionError("Could not connect to the Pinecone index. Check API keys and network.")
        logger.warning("Celery worker successfully connected to Pinecone for writing.")

        # 2. Extract and Chunk Data
        chunks = extract_and_chunk_file(file_path, file_type)
        
        if not chunks:
            raise ValueError(f"File processing yielded no usable text chunks. (Source: {original_filename})")

        # 3. Generate Embeddings (Vectors)
        logger.warning(f"Generating embeddings for {len(chunks)} chunks.")
        # Uses the pre-loaded Sentence Transformer model to convert text to vectors
        embeddings = EMBEDDING_FUNCTION.encode(chunks, show_progress_bar=False).tolist() 

        # 4. Prepare Data for Pinecone Upsert
        vectors_to_upsert = []
        for i, chunk in enumerate(chunks):
            # Create a unique ID for the vector
            vector_id = f"{original_filename}_{i}_{user_id}"
            
            # Create the metadata dictionary
            metadata = {
                "source": original_filename,
                "file_type": file_type,
                "user_id": user_id,
                "timestamp": int(time.time()),
                "text": chunk # Important: store the original text in metadata for RAG retrieval
            }
            
            # Pinecone upsert requires a list of (id, vector_values, metadata) tuples
            vectors_to_upsert.append((vector_id, embeddings[i], metadata))

        # 5. Upsert to Pinecone
        # Pinecone recommends batching for large tasks (e.g., in batches of 100 or 1000)
        logger.warning(f"Upserting {len(vectors_to_upsert)} vectors to Pinecone.")
        
        # Batching loop for robust operation (Optional but recommended)
        batch_size = 100 # Adjust based on performance/free tier limits
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            local_knowledge_base.upsert(vectors=batch)
            logger.info(f"Upserted batch {i//batch_size + 1} of {len(vectors_to_upsert)//batch_size + 1}")


        # 6. Success Log
        logger.warning(f"Task {self.request.id}: Successfully processed and indexed {original_filename}.")
        
        return {'status': 'SUCCESS', 'chunks_indexed': len(vectors_to_upsert)}

    except Exception as e:
        # --- GRACEFUL ERROR HANDLING ---
        error_message = f"Failed to process file {original_filename}: {type(e).__name__}: {str(e)}\nTraceback: {traceback.format_exc()}"
        logger.error(error_message)
        
        # Return a structured failure result to Celery
        return {'status': 'FAILURE', 'error_message': error_message} 
 
    finally:
        # 7. Cleanup (Always runs)
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.warning(f"Cleaned up temp file: {file_path}")