from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import os
from dotenv import load_dotenv
import logging
from datetime import datetime
import asyncio

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv()

# --------------------------------------------------
# Logging configuration
# --------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# --------------------------------------------------
# FastAPI app
# --------------------------------------------------
app = FastAPI(
    title="Mini LLM Gateway - Groq",
    description="FastAPI gateway using Groq + llama-3.1-8b-instant",
    version="1.0.0"
)

# --------------------------------------------------
# CORS
# --------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Startup / Shutdown events
# --------------------------------------------------
@app.on_event("startup")
async def startup_event():
    logger.info("FastAPI application starting")
    logger.info(f"GROQ_API_KEY is set: {bool(os.getenv('GROQ_API_KEY'))}")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("FastAPI application shutting down")

# --------------------------------------------------
# Groq client (lazy loaded)
# --------------------------------------------------
_client = None

def get_groq_client():
    """Lazy-load Groq client"""
    global _client
    if _client is None:
        from groq import Groq
        _client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _client

# --------------------------------------------------
# Data Models
# --------------------------------------------------
class Message(BaseModel):
    role: str  # system | user | assistant
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]
    max_tokens: int = 512
    temperature: float = 0.7


class ChatResponse(BaseModel):
    response: str
    tokens_used: int
    timestamp: str

# --------------------------------------------------
# Health check
# --------------------------------------------------
@app.get("/")
async def health_check():
    return {
        "status": "running",
        "service": "Mini LLM Gateway - Groq",
        "model": "llama-3.1-8b-instant",
        "timestamp": datetime.now().isoformat()
    }

# --------------------------------------------------
# Chat endpoint
# --------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    logger.info(f"Received chat request ({len(request.messages)} messages)")

    try:
        # Convert messages to Groq/OpenAI format
        groq_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in request.messages
        ]

        client = get_groq_client()
        loop = asyncio.get_event_loop()

        # Run blocking Groq call in thread pool
        response = await loop.run_in_executor(
            None,
            lambda: client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=groq_messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        )

        response_text = response.choices[0].message.content
        tokens_used = response.usage.total_tokens if response.usage else 0

        logger.info(f"Response generated | tokens_used={tokens_used}")

        return ChatResponse(
            response=response_text,
            tokens_used=tokens_used,
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error("Groq API error", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={
                "error": str(e),
                "type": type(e).__name__,
                "message": "Check server logs for details"
            }
        )

# --------------------------------------------------
# Local run (optional)
# --------------------------------------------------
# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8001)