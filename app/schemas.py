import uuid
from pydantic import BaseModel, Field


class InvokeRequest(BaseModel):
    input_text: str
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    enable_trace: bool = False


class InvokeResponse(BaseModel):
    session_id: str
    output: str
    citations: list[dict] = []
