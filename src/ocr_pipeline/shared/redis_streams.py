"""Redis Streams client for inter-service messaging."""

import json
import logging
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class RedisStreamClient:
    """Async Redis Streams wrapper for publishing/consuming Pydantic models."""

    def __init__(self, redis):
        self._redis = redis

    async def publish(self, stream: str, message: BaseModel) -> str:
        """Publish a Pydantic model as JSON to a stream."""
        data = {"data": message.model_dump_json()}
        msg_id = await self._redis.xadd(stream, data)
        return msg_id

    async def consume(
        self,
        stream: str,
        group: str,
        consumer: str,
        count: int = 10,
        block_ms: int = 500,
    ) -> list[dict[str, Any]]:
        """Read messages from a consumer group."""
        results = await self._redis.xreadgroup(
            group, consumer, {stream: ">"}, count=count, block=block_ms
        )
        if not results:
            return []
        messages = []
        for _stream_name, entries in results:
            for msg_id, fields in entries:
                raw = fields.get(b"data") or fields.get("data")
                if raw:
                    data = json.loads(raw)
                else:
                    data = {
                        k.decode() if isinstance(k, bytes) else k: v.decode()
                        if isinstance(v, bytes)
                        else v
                        for k, v in fields.items()
                    }
                messages.append({"message_id": msg_id, "data": data})
        return messages

    async def ack(self, stream: str, group: str, message_id: str) -> None:
        """Acknowledge a message in a consumer group."""
        await self._redis.xack(stream, group, message_id)

    async def ensure_group(self, stream: str, group: str) -> None:
        """Create a consumer group, ignoring if it already exists."""
        try:
            await self._redis.xgroup_create(stream, group, id="0", mkstream=True)
        except Exception as e:
            if "BUSYGROUP" in str(e):
                pass
            else:
                raise

    async def publish_dead_letter(self, dead_stream: str, original_stream: str,
                                   message_id: str, error: str, job_id: str = None) -> None:
        """Publish a failed message to the dead letter stream with context."""
        data = {
            "original_stream": original_stream,
            "message_id": str(message_id),
            "error": error,
            "job_id": job_id or "unknown",
        }
        await self._redis.xadd(dead_stream, {"data": json.dumps(data)})
        logger.warning(f"Dead letter: job={job_id} stream={original_stream} error={error}")

    async def health_check(self) -> bool:
        """Return True if Redis is reachable, False otherwise."""
        try:
            return await self._redis.ping()
        except Exception:
            return False
