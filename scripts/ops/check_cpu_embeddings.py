"""One-shot synthetic trial inside the CPU Ollama service's network namespace."""

from __future__ import annotations

import json
import math
import os
import re
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection

from audrey.embedding_profile import EmbeddingProfile, load_profile, load_settings
from audrey.processing_policy import ProcessingPolicy, ProcessingPolicyError

CONFIG = "/app/config.yaml"
_PASSAGES = [
    f"Maintenance log for greenhouse {number}. The west watering valve was inspected "
    f"on April {number}. The crew replaced the cracked gasket, flushed the line and "
    "tested the flow at every bench. The controller stayed in automatic mode. "
    "The next shift should record the pressure after the first watering cycle."
    for number in range(1, 17)
]


class ProbeError(RuntimeError):
    """A fixed diagnostic safe to print without service data."""


def _request(path: str, payload: dict | None = None) -> dict:
    # Direct loopback socket. No environment proxies, redirects or host overrides.
    with closing(HTTPConnection("127.0.0.1", 11434, timeout=30)) as client:
        if payload is None:
            client.request("GET", path)
        else:
            client.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise ProbeError(f"{path} returned HTTP {response.status}")
        body = json.loads(response.read(4 * 1024 * 1024))
        if not isinstance(body, dict) or "error" in body:
            raise ProbeError(f"{path} returned an invalid response")
        return body


def _mismatch(model: str, expected: str, reported: object) -> ProbeError:
    # Never echo an unvalidated provider field, even on a failing setup.
    if not isinstance(reported, str) or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", reported):
        return ProbeError(f"{model} returned an invalid digest")
    return ProbeError(f"{model} digest mismatch. Expected {expected}, received {reported}")


def _verify(profile: EmbeddingProfile) -> None:
    model = profile.model
    policy = ProcessingPolicy({model: profile.digest}, "http://127.0.0.1:11434")
    installed = _request("/api/tags").get("models")
    try:
        policy.assert_local_model_metadata(
            model, installed_models=installed, metadata=_request("/api/show", {"model": model}),
        )
    except ProcessingPolicyError as error:
        if error.code == "local_model_digest_mismatch":
            # The policy already checked uniqueness and digest syntax. Use the
            # same snapshot for diagnostics so a tag update cannot mask the error.
            actual = next((row.get("digest") for row in installed
                           if model in (row.get("name"), row.get("model"))), None)
            raise _mismatch(model, profile.digest, actual) from None
        raise ProbeError(f"{model} — {error}") from None


def _resident(pins: dict[str, str]) -> set[str]:
    rows = _request("/api/ps").get("models")
    if not isinstance(rows, list):
        raise ProbeError("missing residency data")
    loaded = set()
    for row in rows:
        name = row.get("name") or row.get("model")
        if name not in pins or name in loaded:
            raise ProbeError("unexpected resident model")
        if row.get("digest") != pins[name]:
            raise _mismatch(name, pins[name], row.get("digest"))
        if type(row.get("size_vram")) is not int or row["size_vram"] != 0:
            raise ProbeError("CPU-only residency could not be confirmed")
        loaded.add(name)
    return loaded


def _measure(profile: EmbeddingProfile, keep_alive: str, query: str, *, batch: bool = False) -> float:
    # Match verified search, including both identity checks in the wall time.
    started = time.monotonic()
    _verify(profile)
    texts = [profile.query(query)]
    if batch:
        texts.extend(profile.document(text) for text in _PASSAGES)
    reply = _request("/api/embed", {
        "model": profile.model, "input": texts, "truncate": False, "keep_alive": keep_alive,
    })
    if reply.get("model", profile.model) != profile.model:
        raise ProbeError("embedding response model changed")
    _verify(profile)
    profile.normalize_vectors(reply.get("embeddings"), len(texts))
    return time.monotonic() - started


def _pair(profile: EmbeddingProfile, keep_alive: str) -> list[float]:
    # Exercise two simultaneous lookups against one model, including queue time.
    ready = threading.Barrier(2, timeout=5)

    def lookup(query: str) -> float:
        ready.wait()
        return _measure(profile, keep_alive, query)

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(lookup, ("When did the inspection finish?", "Which gasket leaked?")))


def main() -> int:
    stage = "setup"
    try:
        specs = []
        for role in ("text", "history"):
            profile = load_profile(CONFIG, role=role)
            settings = load_settings(CONFIG, role=role)
            limit = float(settings.get("timeout_s", 8))
            if role == "text":
                limit = min(limit, float(settings.get("memory_timeout_s", 8)))
            if not math.isfinite(limit) or limit <= 0:
                raise ProbeError("invalid search budget")
            _verify(profile)
            print(f"Verified {profile.model} ({profile.digest[:12]})")
            specs.append((profile, settings.get("keep_alive", "24h"), min(limit, 8)))
        pins = {profile.model: profile.digest for profile, _, _ in specs}
        if len(pins) != 2:
            raise ProbeError("expected two distinct local embedding models")
        loaded = _resident(pins)
        print("Verified both local model identities. Times include metadata and vector checks.")
        for profile, keep_alive, _ in specs:
            stage = f"{profile.model} first request"
            status = "already resident" if profile.model in loaded else "cold"
            first = _measure(profile, keep_alive, "What maintenance was scheduled for April?")
            print(f"{profile.model} first ({status}) {first:.2f}s")
            loaded = _resident(pins)
            if profile.model not in loaded:
                raise ProbeError("model did not stay resident")
        if loaded != set(pins):
            raise ProbeError("both models must fit together on the CPU")

        slow = []
        for profile, keep_alive, budget in specs:
            stage = f"{profile.model} warm queries"
            warm = _measure(profile, keep_alive, "Which watering valve was inspected?")
            pair = _pair(profile, keep_alive)
            print(f"{profile.model} warm {warm:.2f}s  simultaneous {pair[0]:.2f}s / {pair[1]:.2f}s")
            stage = f"{profile.model} batch search"
            batch = _measure(profile, keep_alive, "What was repaired in greenhouse seven?", batch=True)
            margin = budget - max(warm, *pair, batch)
            if margin <= 0:
                slow.append(profile.model)
            print(f"{profile.model} query + 16 short passages {batch:.2f}s  "
                  f"minimum spare time in {budget:g}s budget {margin:+.2f}s")
            if _resident(pins) != set(pins):
                raise ProbeError("lost CPU residency during search")
        if slow:
            stage = ", ".join(slow)
            raise ProbeError("warm workload reached or exceeded the search budget")
    except Exception as error:  # noqa: BLE001 — never print provider or configuration bodies
        detail = str(error) if isinstance(error, (ProbeError, ProcessingPolicyError)) else type(error).__name__
        print(f"FAIL {stage} — {detail.rstrip('.')}. Keep current routing.")
        return 2 if stage == "setup" else 1
    print("PASS Both models resident with zero VRAM. Synthetic checks fit. Verify real search under load.")
    return 0


def _timeout(_signum, _frame):
    # Bound even stuck worker threads and trickling replies in this one-shot process.
    print("FAIL CPU trial exceeded 90s. Keep current routing.", flush=True)
    os._exit(1)


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(90)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
