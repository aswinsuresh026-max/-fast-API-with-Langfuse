"""
langfuse_observer.py
--------------------
Langfuse v3 compatible observer for your FastAPI chat endpoint.
Uses the new @observe() decorator + get_client() pattern (OTEL-based).

HOW TO RUN:
    uvicorn langfuse_observer:app --reload --port 8002
"""

import os
import uuid
import asyncio
import logging
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from fastapi import HTTPException
from pydantic import BaseModel

# --------------------------------------------------
# 1. Import app from main.py
# --------------------------------------------------
from main import app, get_groq_client

load_dotenv()

# --------------------------------------------------
# Remove main.py's /chat route so ours takes over
# --------------------------------------------------
app.router.routes = [
    r for r in app.router.routes
    if not (hasattr(r, "path") and r.path == "/chat" and "POST" in getattr(r, "methods", []))
]

logger = logging.getLogger(__name__)

# --------------------------------------------------
# 2. Langfuse v3 setup
# --------------------------------------------------
# v3 uses get_client() instead of Langfuse()
# Credentials are read from env variables automatically:
#   LANGFUSE_PUBLIC_KEY
#   LANGFUSE_SECRET_KEY
#   LANGFUSE_HOST  (note: v3 uses LANGFUSE_HOST, not LANGFUSE_BASE_URL)
from langfuse import get_client, observe

langfuse = get_client()

logger.info(f"[Langfuse] v3 client initialized")
logger.info(f"[Langfuse] Public key: {str(os.getenv('LANGFUSE_PUBLIC_KEY', ''))[:12]}...")

# --------------------------------------------------
# 3. Request / Response models
# --------------------------------------------------
class ObservedChatRequest(BaseModel):
    messages: list
    max_tokens: int = 512
    temperature: float = 0.7
    session_id: Optional[str] = None
    user_id: Optional[str] = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": "ENTER THE MESSAGE HERE"}
                    ],
                    "max_tokens": 512,
                    "temperature": 0.7,
                    "session_id": None,
                    "user_id": None
                }
            ]
        }
    }

class ObservedChatResponse(BaseModel):
    response: str
    tokens_used: int
    timestamp: str
    trace_id: str
    session_id: str

class FeedbackRequest(BaseModel):
    trace_id: str
    score: float
    comment: Optional[str] = None

# --------------------------------------------------
# 4. Observed /chat route using Langfuse v3
# --------------------------------------------------
@app.post("/chat", response_model=ObservedChatResponse)
async def observed_chat(request: ObservedChatRequest):

    session_id = request.session_id or str(uuid.uuid4())
    user_id = request.user_id or "anonymous"

    messages_as_dicts = [
        m if isinstance(m, dict) else m.dict()
        for m in request.messages
    ]

    logger.info(f"[Langfuse] Starting trace | session={session_id}")

    # --------------------------------------------------
    # Langfuse v3: use context manager to create a span
    # start_as_current_span creates the root trace span.
    # All child spans nest under it automatically via OTEL.
    # --------------------------------------------------
    with langfuse.start_as_current_observation(
        name="chat-endpoint",
        as_type="span",
        input={"messages": messages_as_dicts},
        metadata={
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "model": "llama-3.1-8b-instant",
            "provider": "groq"
        }
    ) as root_span:

        # Set trace-level attributes (session, user)
        langfuse.update_current_trace(
            session_id=session_id,
            user_id=user_id
        )

        # Get the trace ID so we can return it to the frontend
        trace_id = langfuse.get_current_trace_id()
        logger.info(f"[Langfuse] Trace created | trace_id={trace_id}")

        try:
            # --------------------------------------------------
            # Nested generation span for the actual LLM call
            # --------------------------------------------------
            with langfuse.start_as_current_observation(
                name="groq-llm-call",
                as_type="generation",
                model="llama-3.1-8b-instant",
                input=messages_as_dicts,
                metadata={
                    "temperature": request.temperature,
                    "max_tokens": request.max_tokens
                }
            ) as generation_span:

                # Call Groq — same logic as original main.py
                groq_messages = [
                    {"role": m["role"], "content": m["content"]}
                    for m in messages_as_dicts
                ]

                client = get_groq_client()
                loop = asyncio.get_event_loop()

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
                total_tokens = response.usage.total_tokens if response.usage else 0
                prompt_tokens = response.usage.prompt_tokens if response.usage else 0
                completion_tokens = response.usage.completion_tokens if response.usage else 0

                logger.info(f"[Langfuse] LLM done | tokens={total_tokens}")

                # Update generation span with output + token usage
                # This is what powers cost monitoring in Langfuse
                generation_span.update(
                    output=response_text,
                    usage={
                        "input": prompt_tokens,
                        "output": completion_tokens,
                        "total": total_tokens,
                        "unit": "TOKENS"
                    }
                )

            # Update root span with final output
            root_span.update(output={"response": response_text})

            # Flush immediately so trace appears in dashboard right away
            logger.info(f"[Langfuse] Flushing | trace_id={trace_id}")
            langfuse.flush()
            logger.info(f"[Langfuse] Flush complete | trace_id={trace_id}")

            return ObservedChatResponse(
                response=response_text,
                tokens_used=total_tokens,
                timestamp=datetime.now().isoformat(),
                trace_id=trace_id or "unknown",
                session_id=session_id
            )

        except Exception as e:
            root_span.update(
                output={"error": str(e)},
                level="ERROR",
                status_message=str(e)
            )
            langfuse.flush()
            logger.error("[Langfuse] Error during chat", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail={"error": str(e), "type": type(e).__name__}
            )


# --------------------------------------------------
# 5. Feedback endpoint
# --------------------------------------------------
@app.post("/feedback")
async def submit_feedback(feedback: FeedbackRequest):
    try:
        langfuse.create_score(
            trace_id=feedback.trace_id,
            name="user-feedback",
            value=feedback.score,
            comment=feedback.comment
        )
        logger.info(f"[Langfuse] Feedback recorded | trace={feedback.trace_id} score={feedback.score}")
        return {"status": "ok", "message": "Feedback recorded in Langfuse"}
    except Exception as e:
        logger.error(f"[Langfuse] Feedback error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------
# 6. Flush on shutdown
# --------------------------------------------------
@app.on_event("shutdown")
async def langfuse_shutdown():
    langfuse.flush()
    logger.info("[Langfuse] Flushed all pending traces on shutdown")