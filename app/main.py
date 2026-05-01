import json
import os
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.agent import BedrockAgentClient
from app.schemas import InvokeRequest, InvokeResponse

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = BedrockAgentClient()
    yield


app = FastAPI(
    title="Bedrock Agent API",
    description="FastAPI app that invokes an AWS Bedrock Agent",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/invoke", response_model=InvokeResponse)
async def invoke(req: InvokeRequest) -> InvokeResponse:
    """Send a message to the Bedrock Agent and receive the complete response."""
    try:
        result = await app.state.agent.invoke(
            session_id=req.session_id,
            input_text=req.input_text,
            enable_trace=req.enable_trace,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return InvokeResponse(
        session_id=req.session_id,
        output=result["output"],
        citations=result["citations"],
    )


@app.post("/stream")
async def stream(req: InvokeRequest) -> StreamingResponse:
    """Stream the Bedrock Agent response as Server-Sent Events."""

    async def event_generator():
        try:
            async for chunk in app.state.agent.stream(
                session_id=req.session_id,
                input_text=req.input_text,
            ):
                payload = json.dumps({"text": chunk}, ensure_ascii=False)
                yield f"data: {payload}\n\n"
        except Exception as exc:
            error_payload = json.dumps({"error": str(exc)}, ensure_ascii=False)
            yield f"data: {error_payload}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
