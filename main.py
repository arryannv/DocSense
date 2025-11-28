import os
import json
import time
import shutil
import tempfile
import requests 
import redis
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware 
from pydantic import BaseModel
from typing import Optional, List

# Imports from the new dependency files
from db_config import get_knowledge_base, EMBEDDING_FUNCTION 
from celery_worker import process_file_task 

# ----------------- CONFIGURATION & SETUP -----------------

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash-preview-09-2025"
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"

if not GEMINI_API_KEY:
    print("WARNING: GEMINI_API_KEY not found. LLM calls will fail.")

# Initialize Redis client for chat history (using DB 1)
try:
    redis_client = redis.Redis(host='localhost', port=6379, db=1, decode_responses=True)
    redis_client.ping()
    print("Redis client for Chat History initialized successfully on DB 1.")
except redis.exceptions.ConnectionError:
    print("WARNING: Could not connect to Redis for chat history. Conversation memory will be disabled.")
    redis_client = None

# ----------------- LLM UTILITY FUNCTION -----------------

def call_gemini_api_with_backoff(prompt: str, system_prompt: str, max_retries: int = 5) -> str:
    """Calls the Gemini API using requests with exponential backoff."""
    if not GEMINI_API_KEY:
        return "AI service error: API key is missing."

    headers = {'Content-Type': 'application/json'}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "systemInstruction": {"parts": [{"text": system_prompt}]},
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(GEMINI_API_URL, headers=headers, data=json.dumps(payload), timeout=30)
            response.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
            
            result = response.json()
            candidate = result.get('candidates', [{}])[0]
            generated_text = candidate.get('content', {}).get('parts', [{}])[0].get('text', 'No response generated.')
            return generated_text

        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                delay = 2 ** attempt # Exponential backoff: 1, 2, 4, 8 seconds
                # Note: Not logging retries as errors to the console per instruction
                time.sleep(delay)
            else:
                print(f"Gemini API request failed after {max_retries} attempts.")
                return f"Error: Failed to generate AI response after multiple retries. Details: {e}"

# ----------------- FASTAPI APPLICATION -----------------

app = FastAPI(
    title="Second Brain AI Companion Backend",
    description="API for multi-modal data ingestion and intelligent Q&A.",
)

# CORS configuration
origins = ["*"] # Keeping it open for development flexibility

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"], 
)

# Pydantic models for request/response bodies
class QueryRequest(BaseModel):
    user_id: str
    query: str
    
class QueryResponse(BaseModel):
    answer: str
    context_sources: List[str]


# ----------------- ENDPOINTS -----------------

@app.get("/")
async def root():
    """Simple health check endpoint."""
    return {"status": "ok", "service": "Second Brain Q&A Service"}

@app.get("/kb_status")
async def knowledge_base_status():
    """Returns the Pinecone index statistics, including total vector count."""
    try:
        kb = get_knowledge_base()
        if kb:
            # Pinecone provides index statistics which contain vector counts per namespace
            stats = kb.describe_index_stats() 
            return {"status": "ok", "index_stats": stats} 
        return {"status": "error", "detail": "Pinecone index connection failed."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pinecone connection error: {e}")

@app.post("/upload")
async def upload_file_endpoint(
    file: UploadFile = File(...), 
    file_type: str = "document", 
    user_id: str = "default_user"
):
    """
    Handles file upload, saves it temporarily, and dispatches the task to Celery.
    """
    if file_type not in ["document", "audio"]: 
        raise HTTPException(status_code=400, detail="Unsupported file type specified.")

    # 1. Create a secure, temporary location for the file
    temp_dir = tempfile.gettempdir()
    # Ensure filename is safe and unique
    temp_file_name = f"{user_id}_{os.path.basename(file.filename)}_{os.urandom(8).hex()}"
    temp_file_path = os.path.join(temp_dir, temp_file_name)

    try:
        # 2. Save the uploaded file to the temporary path
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 3. Dispatch the task to the Celery worker
        task = process_file_task.delay(
            file_path=temp_file_path, 
            file_type=file_type, 
            user_id=user_id,
            original_filename=file.filename
        )

        # 4. Return the task ID immediately
        return {
            "status": "success", 
            "task_id": task.id, 
            "filename": file.filename, 
            "message": "File received and processing initiated in background."
        }
    
    except Exception as e:
        # If the file save or task dispatch fails, raise an error
        raise HTTPException(status_code=500, detail=f"Failed to process file upload: {e}")


@app.post("/ask", response_model=QueryResponse)
async def intelligent_q_and_a(request: QueryRequest):
    """
    Intelligent Q&A Service endpoint using RAG and Conversation Memory.
    """
    
    # --- LAZY LOADING OF PINECONE CLIENT ---
    knowledge_base = get_knowledge_base()
    if knowledge_base is None:
        raise HTTPException(status_code=500, detail="Database service is unavailable. Check db_config.py.")


    # --- CONVERSATION MEMORY RETRIEVAL ---
    chat_history = ""
    history_key = f"chat_history:{request.user_id}"
    MAX_HISTORY_MESSAGES = 6 # Keep the last 6 messages (3 turns: User/Assistant)
    
    if redis_client:
        try:
            # LTRIM stores in LIFO, so we retrieve LTRIM'd data (0-5)
            raw_history = redis_client.lrange(history_key, 0, MAX_HISTORY_MESSAGES - 1)
            
            history_list = [json.loads(h) for h in raw_history]
            history_list.reverse() # Reversing to ensure chronological order for the LLM

            history_lines = [
                f"User: {h['user']}\nAssistant: {h['assistant']}"
                for h in history_list
            ]
            
            if history_lines:
                chat_history = "\n---\n".join(history_lines)

        except Exception as e:
            print(f"Redis History Retrieval Error: {e}")
            chat_history = "" # Disable history if retrieval fails


    # 1. Retrieval Strategy (Semantic Search using Pinecone)
    MAX_RETRIES = 3
    retry_count = 0
    
    # Augment the search query with history for better context retrieval
    search_query = request.query
    if chat_history:
        # Concatenate history to the current query for more contextual embedding
        search_query = request.query + "\n\n[Previous Context]\n" + chat_history
    
    # 1a. Embed the (possibly augmented) search query
    try:
        # Ensure EMBEDDING_FUNCTION is available and works
        query_vector = EMBEDDING_FUNCTION.encode(search_query).tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding function failed: {e}")
        
    results = {}
    while retry_count < MAX_RETRIES:
        try:
            # 1b. Query Pinecone using the vector
            results = knowledge_base.query(
                vector=query_vector, 
                top_k=5, 
                filter={"user_id": request.user_id}, # Filter documents specific to the user
                include_metadata=True
            )
            break 
            
        except Exception as e:
            print(f"Pinecone Query Error: {e}")
            if retry_count < MAX_RETRIES - 1:
                time.sleep(1) 
                retry_count += 1
            else:
                raise HTTPException(status_code=500, detail="Error retrieving context from knowledge base after multiple retries.")

    retrieved_documents = [match.metadata['text'] for match in results.matches if 'text' in match.metadata]
    context_sources = [match.metadata.get('source', 'Unknown Source') for match in results.matches if 'source' in match.metadata]
    
    context_string = "\n---\n".join(retrieved_documents)
    
    if not retrieved_documents:
        context_string = "NO KNOWLEDGE BASE CONTEXT FOUND. Rely only on chat history if provided."

    # 2. LLM Synthesis (RAG + History)
    system_prompt = (
        "You are an intelligent 'Second Brain' companion. Your task is to analyze the "
        "provided **KNOWLEDGE BASE CONTEXT** and **CHAT HISTORY** to answer the user's **QUESTION** concisely and accurately. "
        "Prioritize the KNOWLEDGE BASE CONTEXT for factual information. Use the CHAT HISTORY to maintain "
        "context and resolve ambiguous pronouns (e.g., 'it', 'that topic'). "
        "If the context and history do not contain the answer, state that you cannot find the information."
    )
    
    prompt = f"""
    CHAT HISTORY:
    ---
    {chat_history if chat_history else 'No previous conversation history.'}
    ---
    
    KNOWLEDGE BASE CONTEXT:
    ---
    {context_string}
    ---
    
    QUESTION: {request.query}
    """
    
    # Call the robust API helper function
    final_answer = call_gemini_api_with_backoff(prompt, system_prompt)
    
    if final_answer.startswith("Error:"):
        raise HTTPException(status_code=500, detail=final_answer)

    # --- CONVERSATION MEMORY STORAGE ---
    if redis_client:
        try:
            # Prepare the new history entry
            new_history_entry = json.dumps({
                "user": request.query,
                "assistant": final_answer,
                "timestamp": int(time.time())
            })
            
            # Add new turn to the head of the list (LPUSH = LIFO)
            redis_client.lpush(history_key, new_history_entry)
            
            # Trim the list to MAX_HISTORY_MESSAGES to prevent unbounded growth
            redis_client.ltrim(history_key, 0, MAX_HISTORY_MESSAGES - 1)
            
        except Exception as e:
            print(f"Redis History Storage Error: {e}")
            
    # 3. Return Final Response
    return QueryResponse(
        answer=final_answer,
        context_sources=list(set(context_sources)) # Remove duplicate source names
    )