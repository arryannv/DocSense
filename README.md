Project Title: Second Brain AI Companion Backend (FastAPI + Celery/ChromaDB/Gemini)

Overview

This project is a high-performance, Retrieval-Augmented Generation (RAG) microservice designed to ingest data asynchronously and provide intelligent, context-aware Q&A.

It solves the problem of long-running, resource-intensive tasks (like file ingestion and embedding generation) by offloading them to a background worker, ensuring the main API remains fast and responsive.

Technology Stack:

This application is built using a modern, distributed architecture combining the following key technologies:

API & Web Server:

FastAPI: The high-performance Python web framework handling all API requests.

Asynchronous Processing:

Celery: The powerful distributed task queue used to process file uploads, chunk documents, and generate embeddings in the background.

Redis: Used as the Celery message broker (queue) and backend (status tracking). It also serves as the dedicated store for maintaining Conversation Memory.

Knowledge Base:

ChromaDB: The dedicated vector database responsible for storing document chunks and their resulting vector embeddings.

Artificial Intelligence:

Google Gemini SDK: Directly integrated for generating high-quality embeddings and synthesizing answers using the Gemini 2.5 Flash model.

Deployment:

Docker & Docker Compose: Used to containerize and orchestrate the entire four-service architecture.

🏗️ Architecture

The application runs as four independent, interconnected services managed via Docker Compose.

App (FastAPI, Python): This is the Frontend API. It serves as the user-facing entry point, responsible for handling incoming requests (like submitting a document for processing). Its primary roles are dispatching these long-running tasks to the Celery queue and providing status checks on those tasks. It is externally accessible at http://localhost:8080.

Redis: This service functions as both the Message Broker and the Task Backend for Celery. It manages the task queue, holding jobs until a worker is available, and stores the results and state of completed tasks. It also hosts the Conversation Memory store.

ChromaDB: This dedicated Vector Database is used to store document chunks and their corresponding vector embeddings. It is the core component for the RAG process, allowing the system to perform fast, relevant searches against the processed documents.

Worker (Celery, Python): This is the Background Worker. It monitors the Redis queue, consumes tasks, and executes the core processing logic. This worker uses the Gemini SDK to process documents and generate embeddings, and persists data in ChromaDB.

📁 Project Structure

.
├── .gitignore          # Specifies files/directories to ignore
├── docker-compose.yml  # Defines all 4 services and their networking
├── requirements.txt    # Python dependencies
├── main.py             # FastAPI entry point, handles task dispatching and Q&A (RAG)
├── tasks.py            # Defines the Celery tasks (e.g., embedding/RAG logic)
├── celery_config.py    # Celery application setup and configuration
└── db_config.py        # Centralized utility for initializing ChromaDB connection


⚙️ Configuration

This project requires your Gemini API key to function.

Create a .env file in the root directory:

# --- Required for Gemini SDK usage ---
GEMINI_API_KEY="AIzaSy...your-gemini-key-goes-here"

# --- Optional: Custom configuration for services ---
# REDIS_HOST="redis"  # Used internally by Celery and Worker
# CHROMA_HOST="chroma" # Used internally by Worker


API Key: Replace the placeholder with your actual Gemini API key. Docker Compose will automatically inject this into the necessary services (app and worker).

🛠️ Prerequisites

Before starting, ensure you have the following installed:

Docker & Docker Compose: Required to run all four services in isolated containers.

Python 3.9+ (Optional, for local development/testing outside Docker).

⬇️ Setup and Installation

1. Clone the repository

git clone <your-repo-link>
cd <your-repo-name>


2. Build and Run Services (Recommended)

This single command builds the Python application image and starts all four services (App, Redis, Chroma, Worker) with the correct networking:

# Reads the .env file, builds the image, and starts all services.
docker-compose up --build


3. Verification

Once all services are running:

FastAPI App: Accessible at http://localhost:8080.

ChromaDB: Accessible at http://localhost:8000.

Celery Worker: Check your Docker logs (docker-compose logs worker) to ensure the worker is connected to Redis and waiting for tasks. It should show a message like Celery: Ready.

🧪 Usage Examples

1. Submit a File for Background Processing

The /upload endpoint saves the file and returns a task ID immediately, allowing the client to continue without waiting for the embedding process to finish.

# Example cURL command (replace 'file=@' with your actual file path)
curl -X POST "http://localhost:8080/upload?user_id=personal_notes" \
     -F "file=@/path/to/my_document.pdf" \
     -F "file_type=document"


Expected Response:

{
  "status": "success",
  "task_id": "a1b2c3d4-e5f6-7890-1234-567890abcdef",
  "filename": "my_document.pdf",
  "message": "File received and processing initiated in background."
}


2. Intelligent Q&A with RAG

Use the /ask endpoint to query the content you have already indexed. This endpoint uses the ChromaDB knowledge base (filtered by user_id) and Redis chat history to generate a contextually relevant answer using Gemini 2.5 Flash.

curl -X POST "http://localhost:8080/ask" \
     -H "Content-Type: application/json" \
     -d '{"user_id": "personal_notes", "query": "What are the three main conclusions from the document I uploaded?"}'


Expected Response:

{
  "answer": "The document's three main conclusions are...",
  "context_sources": ["my_document.pdf", "another_document.txt"]
}
