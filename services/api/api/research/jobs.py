"""Job state in Redis: one JSON document per job, 24 h TTL."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

TTL_S = 86400


class JobStore:
    def __init__(self, redis):
        self.r = redis

    async def create(self, params: dict[str, Any]) -> dict[str, Any]:
        job = {"job_id": uuid.uuid4().hex, "status": "queued", "created_at": time.time(), "params": params,
               "steps": [], "result": None, "error": None}
        await self._save(job)
        return job

    async def get(self, job_id: str) -> dict[str, Any] | None:
        raw = await self.r.get(f"job:{job_id}")
        return json.loads(raw) if raw else None

    async def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        job = await self.get(job_id)
        if job is None:
            return None
        step = fields.pop("step", None)
        if step:
            job["steps"].append({"ts": time.time(), **step})
        job.update(fields)
        job["updated_at"] = time.time()
        await self._save(job)
        return job

    async def _save(self, job: dict[str, Any]) -> None:
        await self.r.set(f"job:{job['job_id']}", json.dumps(job, default=str), ex=TTL_S)
