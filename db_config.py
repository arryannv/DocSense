import os
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
# Note: You need to install the Pinecone client: pip install pinecone-client

# --- PINECONE CONFIG ---
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
VECTOR_DIMENSION = 384 # Matches the dimension of all-MiniLM-L6-v2

# 1. Define the Embedding Function
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
EMBEDDING_FUNCTION = SentenceTransformer(EMBEDDING_MODEL)
print(f"Loading open-source embedding model: {EMBEDDING_MODEL}")

def get_knowledge_base():
    """Returns the Pinecone Index object for retrieval and indexing.
    Initializes the index if it does not already exist.
    """
    try:
        # Check for required environment variables
        if not PINECONE_API_KEY or not PINECONE_INDEX_NAME:
            raise ValueError("Required environment variables (PINECONE_API_KEY, PINECONE_INDEX_NAME) are not set.")
            
        # 1. Initialize Pinecone Client (modern client only needs the API key)
        pinecone = Pinecone(api_key=PINECONE_API_KEY)

        # 2. Check if the index exists, create it if necessary (only needs to run once)
        if PINECONE_INDEX_NAME not in pinecone.list_indexes().names:
             pinecone.create_index(
                 name=PINECONE_INDEX_NAME,
                 dimension=VECTOR_DIMENSION,
                 metric='cosine',
                 # Using ServerlessSpec is the modern, recommended approach
                 spec=ServerlessSpec(cloud='aws', region='us-west-2')
             )
             print(f"Created new Pinecone serverless index: {PINECONE_INDEX_NAME}")
             
        # 3. Connect to the index
        knowledge_base = pinecone.Index(PINECONE_INDEX_NAME)
        return knowledge_base
    
    except Exception as e:
        print(f"FATAL ERROR: Could not connect to Pinecone. Ensure API key and index name are correct. Details: {e}")
        return None