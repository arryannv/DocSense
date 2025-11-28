import os
from celery import Celery
from dotenv import load_dotenv

load_dotenv()

# Get Redis URI from environment variables (Celery requires a specific setup)
# This assumes you have REDIS_URI=redis://localhost:6379/0 in your .env file
REDIS_URI = os.getenv("REDIS_URI", "redis://localhost:6379/0")

celery_app = Celery(
    'twinmind_worker',
    broker=REDIS_URI,  # Connection for tasks queuing
    backend=REDIS_URI   # Connection for storing task results
)

# Optional: Set a timezone for scheduling tasks
celery_app.conf.timezone = 'UTC'