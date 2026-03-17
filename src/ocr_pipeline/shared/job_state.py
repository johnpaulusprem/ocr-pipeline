"""Job state management using Redis hashes."""
import json


class JobStateManager:
    def __init__(self, redis, key_prefix: str = "job"):
        self._redis = redis
        self._prefix = key_prefix

    async def _set_ttl(self, key: str, ttl_seconds: int = 3600):
        """Set expiry on a Redis key. Default 1 hour."""
        await self._redis.expire(key, ttl_seconds)

    async def create(self, job_id: str, total_regions: int, doc_type: str, page_count: int = 0):
        key = f"{self._prefix}:{job_id}"
        await self._redis.hset(key, mapping={
            "status": "processing",
            "doc_type": doc_type,
            "total_regions": str(total_regions),
            "completed_regions": "0",
            "page_count": str(page_count),
        })
        await self._set_ttl(key)

    async def update_regions(self, job_id: str, total_regions: int):
        """Update total region count for a job (called after layout analysis)."""
        await self._redis.hset(f"{self._prefix}:{job_id}", "total_regions", str(total_regions))

    async def store_page_keys(self, job_id: str, page_s3_keys: list[str], digital_text_pages: dict = None):
        """Store page S3 keys and digital text so Orchestrator can retrieve them later."""
        key = f"{self._prefix}:{job_id}:pages"
        await self._redis.hset(key, mapping={
            "page_s3_keys": json.dumps(page_s3_keys),
            "digital_text_pages": json.dumps(digital_text_pages or {}),
        })
        await self._set_ttl(key)

    async def get_page_keys(self, job_id: str) -> tuple[list[str], dict]:
        """Retrieve page S3 keys and digital text pages."""
        key = f"{self._prefix}:{job_id}:pages"
        raw = await self._redis.hgetall(key)
        page_keys_raw = raw.get(b"page_s3_keys") or raw.get("page_s3_keys", b"[]")
        digital_raw = raw.get(b"digital_text_pages") or raw.get("digital_text_pages", b"{}")
        if isinstance(page_keys_raw, bytes):
            page_keys_raw = page_keys_raw.decode()
        if isinstance(digital_raw, bytes):
            digital_raw = digital_raw.decode()
        return json.loads(page_keys_raw), json.loads(digital_raw)

    async def update_status(self, job_id: str, status: str):
        """Update job status (processing -> completed/failed)."""
        await self._redis.hset(f"{self._prefix}:{job_id}", "status", status)

    async def get(self, job_id: str) -> dict:
        return await self._redis.hgetall(f"{self._prefix}:{job_id}")

    async def increment_completed(self, job_id: str) -> int:
        return await self._redis.hincrby(f"{self._prefix}:{job_id}", "completed_regions", 1)

    _COMPLETE_SCRIPT = """
    local key = KEYS[1]
    local done = redis.call('HINCRBY', key, 'completed_regions', 1)
    local total = tonumber(redis.call('HGET', key, 'total_regions') or '0')
    if done >= total and total > 0 then
        redis.call('HSET', key, 'status', 'merging')
        return 1
    end
    return 0
    """

    async def increment_and_check_complete(self, job_id: str) -> bool:
        """Atomically increment completed count and check if job is done.
        Returns True exactly ONCE — only the replica that completes the final region gets True.
        This prevents duplicate merge triggers across multiple Orchestrator replicas.
        """
        key = f"{self._prefix}:{job_id}"
        result = await self._redis.eval(self._COMPLETE_SCRIPT, 1, key)
        return result == 1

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
