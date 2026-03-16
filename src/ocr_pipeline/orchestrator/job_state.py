"""Job state management using Redis hashes."""
import json


class JobStateManager:
    def __init__(self, redis, key_prefix: str = "job"):
        self._redis = redis
        self._prefix = key_prefix

    async def create(self, job_id: str, total_regions: int, doc_type: str, page_count: int = 0):
        key = f"{self._prefix}:{job_id}"
        await self._redis.hset(key, mapping={
            "status": "processing",
            "doc_type": doc_type,
            "total_regions": str(total_regions),
            "completed_regions": "0",
            "page_count": str(page_count),
        })

    async def update_status(self, job_id: str, status: str):
        """Update job status (processing -> completed/failed)."""
        await self._redis.hset(f"{self._prefix}:{job_id}", "status", status)

    async def get(self, job_id: str) -> dict:
        return await self._redis.hgetall(f"{self._prefix}:{job_id}")

    async def increment_completed(self, job_id: str) -> int:
        return await self._redis.hincrby(f"{self._prefix}:{job_id}", "completed_regions", 1)

    async def store_region_result(self, job_id: str, region_id: str, result: dict):
        await self._redis.hset(f"{self._prefix}:{job_id}:results", region_id, json.dumps(result))

    async def get_all_results(self, job_id: str) -> dict:
        raw = await self._redis.hgetall(f"{self._prefix}:{job_id}:results")
        return {
            k.decode() if isinstance(k, bytes) else k:
            json.loads(v.decode() if isinstance(v, bytes) else v)
            for k, v in raw.items()
        }

    async def is_complete(self, job_id: str) -> bool:
        state = await self.get(job_id)
        total = int(state.get(b"total_regions", state.get("total_regions", 0)))
        done = int(state.get(b"completed_regions", state.get("completed_regions", 0)))
        return done >= total and total > 0
