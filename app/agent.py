import asyncio
import os
import threading
from typing import AsyncIterator

import boto3
from botocore.exceptions import BotoCoreError, ClientError


class BedrockAgentClient:
    def __init__(self) -> None:
        self._client = boto3.client(
            "bedrock-agent-runtime",
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
        )
        self._agent_id = os.environ["BEDROCK_AGENT_ID"]
        self._agent_alias_id = os.environ["BEDROCK_AGENT_ALIAS_ID"]

    # ---------- non-streaming ----------

    def _invoke_sync(
        self, session_id: str, input_text: str, enable_trace: bool
    ) -> dict:
        response = self._client.invoke_agent(
            agentId=self._agent_id,
            agentAliasId=self._agent_alias_id,
            sessionId=session_id,
            inputText=input_text,
            enableTrace=enable_trace,
        )

        output_parts: list[str] = []
        citations: list[dict] = []

        for event in response["completion"]:
            if "chunk" in event:
                chunk = event["chunk"]
                if "bytes" in chunk:
                    output_parts.append(chunk["bytes"].decode("utf-8"))
                if "attribution" in chunk:
                    citations.extend(chunk["attribution"].get("citations", []))

        return {"output": "".join(output_parts), "citations": citations}

    async def invoke(
        self, session_id: str, input_text: str, enable_trace: bool = False
    ) -> dict:
        """Send a message to the agent and wait for the complete response."""
        return await asyncio.to_thread(
            self._invoke_sync, session_id, input_text, enable_trace
        )

    # ---------- streaming ----------

    async def stream(
        self, session_id: str, input_text: str
    ) -> AsyncIterator[str]:
        """Yield text chunks from the agent as they arrive (Server-Sent Events)."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()

        def _run() -> None:
            try:
                response = self._client.invoke_agent(
                    agentId=self._agent_id,
                    agentAliasId=self._agent_alias_id,
                    sessionId=session_id,
                    inputText=input_text,
                )
                for event in response["completion"]:
                    if "chunk" in event:
                        chunk = event["chunk"]
                        if "bytes" in chunk:
                            text = chunk["bytes"].decode("utf-8")
                            loop.call_soon_threadsafe(queue.put_nowait, text)
            except (BotoCoreError, ClientError) as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=_run, daemon=True).start()

        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
