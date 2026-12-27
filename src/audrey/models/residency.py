"""Keep frequent local generators warm without stopping other Ollama clients."""

from __future__ import annotations

import asyncio
import time

import httpx
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from audrey.metrics import gpu_residency_checks
from audrey.models.registry import _location_from_tag
from audrey.processing_policy import ProcessingPolicyError, _model_name


class GpuResidency(BaseModel):
    """One cooldown per preferred model, shared by ordinary and Private clients.

    The clients retain their own endpoints and verification. Never issue a stop
    or a dummy generation. Only set the idle timer on the actual request.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    warm_models: list[str] = Field(min_length=1)
    warm_seconds: int = Field(gt=0)
    other_seconds: int = Field(gt=0)
    recovery_cooldown_seconds: int = Field(gt=0)
    _next_release: dict[str, float] = PrivateAttr(default_factory=dict)
    _retry_probe: float = PrivateAttr(default=0.0)

    @field_validator("warm_models")
    @classmethod
    def local_tags(cls, models: list[str]) -> list[str]:
        try:
            if len(set(models)) == len(models) and all(_model_name(m) == m for m in models):
                return models
        except ProcessingPolicyError:
            pass
        raise ValueError("GPU warm models need distinct, explicit local tags")

    async def _placement(self, client: httpx.AsyncClient, model: str) -> str:
        # Ollama reports per-model placement, not free space on either GPU.
        # Read only the target row. Never infer pressure from tag sizes on disk.
        if time.monotonic() < self._retry_probe:
            return "unknown"
        try:
            async with asyncio.timeout(0.5):
                response = await client.get("/api/ps", follow_redirects=False)
                rows = response.raise_for_status().json()["models"]
            if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
                return "unknown"
            matches = [r for r in rows if model in (r.get("name"), r.get("model"))]
            if not matches:
                return "cold"
            if len(matches) != 1:
                return "unknown"
            row = matches[0]
            if row.get("name", model) != model or row.get("model", model) != model:
                return "unknown"
            # Multiple tags can share one runner. Do not request immediate
            # release if it could also affect a different resident alias.
            digest = row.get("digest")
            if digest and any(r is not row and r.get("digest") == digest for r in rows):
                return "unknown"
            size, vram = row.get("size"), row.get("size_vram")
            if (type(size) is not int or type(vram) is not int or size <= 0
                    or not 0 <= vram <= size or row.get("remote_model") or row.get("remote_host")):
                return "unknown"
            if vram == size:
                return "gpu"
            return "partial" if vram else "cpu"
        except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError):
            # Optional metadata must never block a stream or expose response bodies.
            self._retry_probe = time.monotonic() + 30
            return "unknown"

    async def keep_alive(self, client: httpx.AsyncClient, model: str) -> int | None:
        if _location_from_tag(model.strip().lower()) == "cloud":
            return None
        if model not in self.warm_models:
            return self.other_seconds
        state = await self._placement(client, model)
        now = time.monotonic()
        seconds = self.warm_seconds
        if state in {"partial", "cpu"}:
            # Release *after* this generation so the next request can load
            # afresh. Persistent pressure must not trigger a reload per call.
            if now >= self._next_release.get(model, 0):
                self._next_release[model] = now + self.recovery_cooldown_seconds
                seconds = 0
            else:
                seconds = self.other_seconds
        gpu_residency_checks.labels(
            model=model, placement=state, action="release" if not seconds else "retain",
        ).inc()
        return seconds
