"""Job state in Redis: one JSON document per job, 24 h TTL."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

TTL_S = 86400


class JobStore:
    """Stores research jobs in Redis so the API (which creates them) and the worker (which runs
    them) share state.
    """
    def __init__(self, redis):
        self.r = redis

    async def create(self, params: dict[str, Any], consumer: str | None = None) -> dict[str, Any]:
        """Create a queued job with a new random id and return it. ``consumer`` owns the job: the
        worker answers with that consumer's permissions.
        """
        job = {"job_id": uuid.uuid4().hex, "status": "queued", "created_at": time.time(), "params": params, "consumer": consumer,
               "steps": [], "result": None, "error": None}
        await self._save(job)
        return job

    async def get(self, job_id: str) -> dict[str, Any] | None:
        """Load a job, or None if it never existed or expired."""
        raw = await self.r.get(f"job:{job_id}")
        return json.loads(raw) if raw else None

    async def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        """Change fields of a job. A ``step`` argument is appended to the job's progress list
        instead of replacing it.
        """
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
        """Write the job back with a fresh 24-hour TTL."""
        await self.r.set(f"job:{job['job_id']}", json.dumps(job, default=str), ex=TTL_S)
