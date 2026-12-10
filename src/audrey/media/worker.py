"""The media worker's durable video and scanned-document claim loop.

Runs in its own container. Polls `POST /v1/files/jobs/claim` and dispatches
leased videos or scanned PDFs to their bounded pipeline before posting results
back to Audrey.

Two invariants this file exists to hold:

**It never writes sqlite.** `UploadsDB` is one connection with no WAL behind
an in-process lock. A second container writing that file breaks the
single-writer contract quietly. Everything goes back through HTTP.

**It never speaks to a model.** No Ollama address, and compose keeps it off
the network that could reach one. Every fairness guarantee in
`scheduling.py` is bypassed the moment a worker calls Ollama directly, and
it is bypassed silently and only under load — so the invariant is
established now, while there is nothing here that would want to break it.

Service connection and video runtime settings come from environment. Settings
owned by Audrey, including frame and OCR limits, ride on each claim so the
worker does not mount or parse `config.yaml`.

    AUDREY_ENDPOINT      default http://audrey:8000
    KB_SERVICE_TOKEN     required
    POLL_SECONDS         default 10
    WORK_DIR             default /tmp/media-worker
    ONCE                 set to 1 to take a single job and exit
    WHISPER_MODEL        default "small" — must be baked into the image
    TRANSCRIBE_BUDGET_S  default 1440 (24 min); 0 disables the cap
    FRAME_BUDGET_S       default 900 (15 min); 0 disables the cap. Bounded by
                         the lease, not by patience — keyframes_max frames at
                         vision.timeout_s each can exceed lease_minutes.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
from pathlib import Path

from audrey.media.audio import FFmpegFailedError, FFmpegMissingError, extract_audio, probe
from audrey.media.describe import DEFAULT_BUDGET_S, DescribeFailedError, describe_frames
from audrey.media.frames import extract_frames, select_frames
from audrey.media.ocr import (
    DEFAULT_DPI,
    DEFAULT_LANGUAGE,
    DEFAULT_MAX_CHARS,
    DEFAULT_MAX_PAGES,
    DEFAULT_TIMEOUT_S,
    OcrFailedError,
    OcrUnavailableError,
    ocr_pdf,
)

# `post` and `Stopping` moved to `service.py` in Phase 41, when media-fetcher
# needed the same two things. Imported by name rather than by module so
# `audrey.media.worker.post` still resolves — several test modules patch it
# there, and the sidecars are the one place where the HTTP client being
# monkeypatchable at a stable path is load-bearing.
from audrey.media.service import (
    DEFAULT_ENDPOINT,
    DEFAULT_POLL_SECONDS,
    HTTP_TIMEOUT_S,
    Stopping,
    post,
)
from audrey.media.stt import (
    DEFAULT_MODEL,
    TranscriptionFailedError,
    WhisperUnavailableError,
    transcribe,
)

__all__ = [
    "DEFAULT_ENDPOINT",
    "DEFAULT_POLL_SECONDS",
    "HTTP_TIMEOUT_S",
    "Stopping",
    "handle_job",
    "main",
    "post",
    "run",
]

log = logging.getLogger("media-worker")

#: What this container reports as the origin of a transcript it produced
#: itself. Duplicated from `audrey.media.fetch.SOURCE_WHISPER` rather than
#: imported: that module lives only in the media-fetcher image, and importing
#: it here would make the worker fail at start over a three-word constant.
WHISPER_SOURCE = "whisper"

# A transcript for a long video is a large POST. It goes to audrey directly
# over the compose network, not through cloudflared, so the 100 MB edge cap
# that shaped Phase 32 does not apply here — but a slow read on a big body
# still shouldn't look like a hung worker.
RESULT_TIMEOUT_S = 300


def handle_job(
    job: dict,
    *,
    endpoint: str,
    token: str,
    work_dir: Path,
    model_size: str = DEFAULT_MODEL,
    budget_s: float | None = None,
    frame_budget_s: float | None = DEFAULT_BUDGET_S,
) -> None:
    """Dispatch one leased file to its bounded worker pipeline."""
    if job.get("kind") == "text" and job.get("mime") == "application/pdf":
        _handle_ocr_job(
            job,
            endpoint=endpoint,
            token=token,
            work_dir=work_dir,
        )
        return
    _handle_video_job(
        job,
        endpoint=endpoint,
        token=token,
        work_dir=work_dir,
        model_size=model_size,
        budget_s=budget_s,
        frame_budget_s=frame_budget_s,
    )


def _handle_ocr_job(
    job: dict,
    *,
    endpoint: str,
    token: str,
    work_dir: Path,
) -> None:
    """OCR one scanned PDF and report its complete text to Audrey."""
    file_id = job["file_id"]
    source = Path(job["path"])
    lease_id = job["lease_id"]
    if not source.exists():
        _report_failure(
            endpoint,
            token,
            file_id,
            lease_id,
            f"source not readable at {source} — check the media-worker mount",
        )
        return

    settings = job.get("ocr") or {}
    try:
        result = ocr_pdf(
            source,
            work_dir / f"{file_id}.ocr",
            language=str(settings.get("language") or DEFAULT_LANGUAGE),
            dpi=int(settings.get("dpi") or DEFAULT_DPI),
            max_pages=int(settings.get("max_pages") or DEFAULT_MAX_PAGES),
            max_chars=int(settings.get("max_chars") or DEFAULT_MAX_CHARS),
            timeout_s=float(settings.get("timeout_s") or DEFAULT_TIMEOUT_S),
        )
    except OcrUnavailableError:
        # A missing executable breaks the image, not this PDF. Let the lease
        # expire so every queued document survives while the image is rebuilt.
        raise
    except OcrFailedError as exc:
        _report_failure(endpoint, token, file_id, lease_id, str(exc))
        return

    status, body = post(
        endpoint,
        f"/v1/files/{file_id}/ocr-result",
        token,
        {
            "lease_id": lease_id,
            "text": result.text,
            "pages": result.pages,
            "language": result.language,
            "page_spans": result.page_spans,
            "source_stamp": result.source_stamp,
        },
        timeout=RESULT_TIMEOUT_S,
    )
    if status != 200:
        log.warning("worker: OCR result rejected for %s (%s): %s", file_id, status, body)


def _handle_video_job(
    job: dict,
    *,
    endpoint: str,
    token: str,
    work_dir: Path,
    model_size: str,
    budget_s: float | None,
    frame_budget_s: float | None,
) -> None:
    """Process one video job and report it. Any failure is reported.

    A worker that dies without reporting leaves the row in `processing` until
    the lease expires. That recovers, but it costs a full lease period and
    tells the user nothing in the meantime — so ffmpeg's and whisper's opinion
    of the file gets posted as a failure rather than raised.

    The two exceptions are `FFmpegMissingError` and `WhisperUnavailableError`,
    which say the *image* is broken rather than the file. Those propagate:
    failing the row would burn every queued video's attempts while the image
    is being fixed, and they would all be `failed` by the time it was.
    """
    file_id = job["file_id"]
    source = Path(job["path"])
    lease_id = job["lease_id"]
    claimed_at = time.monotonic()

    if not source.exists():
        # The mount is wrong, or the file was deleted under us. Either way the
        # worker cannot fix it by retrying, so say so plainly.
        _report_failure(
            endpoint, token, file_id, lease_id,
            f"source not readable at {source} — check the media-worker mount",
        )
        return

    # Phase 41 step 4. A fetched video may arrive with the site's own caption
    # track already parsed, in which case there is nothing for whisper to do:
    # the words are written down, by a human in the `subtitles` case, and they
    # cost seconds against the 74s a nine-minute video takes to transcribe here.
    #
    # The audio pass is skipped ENTIRELY — no demux either, since the wav exists
    # only to feed whisper. Captions already use the source clock. For Whisper
    # the audio extractor preserves that clock in the intermediate WAV.
    handed = job.get("transcript") or {}
    handed_segments = [
        s for s in (handed.get("segments") or []) if str(s.get("text", "")).strip()
    ]

    # Extract to the container's own work dir. The uploads mount is read-only
    # on purpose: the worker reads sources and posts results over HTTP, and
    # nothing about that requires write access to another service's data.
    wav = work_dir / f"{file_id}.wav"
    try:
        info = probe(source)
        segments: list[dict] = []
        audio_duration = 0.0
        if handed_segments:
            segments = handed_segments
            transcript_source = str(handed.get("source") or "")
            log.info(
                "worker: %s came with %d %s segments — skipping whisper",
                file_id, len(segments), transcript_source or "unattributed",
            )
        else:
            transcript_source = WHISPER_SOURCE
            audio_duration = extract_audio(source, wav)
            if audio_duration > 0 and wav.exists():
                segments = [
                    s.as_payload()
                    for s in transcribe(wav, model_size=model_size, budget_s=budget_s)
                ]
            else:
                # No audio stream at all. Not a failure — the file may still
                # have visual content Phase 36 will want, and the row completes
                # with an empty transcript rather than an error nobody can act
                # on.
                log.info("worker: %s has no audio, nothing to transcribe", file_id)
    except (FFmpegMissingError, WhisperUnavailableError) as e:
        log.error("worker: %s", e)
        raise
    except (FFmpegFailedError, TranscriptionFailedError) as e:
        _report_failure(endpoint, token, file_id, lease_id, str(e))
        return
    finally:
        # The wav is an intermediate and can be a large fraction of the source
        # — 18 MB for nine minutes. Left behind these accumulate inside the
        # container, where nobody would think to look.
        wav.unlink(missing_ok=True)

    frames: list[dict] = []
    planned = 0
    if info.has_video:
        frame_dir = work_dir / f"{file_id}.frames"
        try:
            frames, planned = _visual_pass(
                source, frame_dir, job,
                endpoint=endpoint, token=token,
                budget_s=_frame_budget(job, claimed_at, frame_budget_s),
                segments=segments,
            )
        except FFmpegFailedError as e:
            # A video stream that will not decode. The transcript may already
            # be good, but reporting success would leave a video that is
            # silently half-ingested and looks complete.
            _report_failure(endpoint, token, file_id, lease_id, str(e))
            return
        except DescribeFailedError as e:
            # Vision is down. Not this file's fault and not fixable by
            # retrying it now — fail so the lease is released and the attempt
            # counted, rather than posting a video with no visual half and
            # calling it done.
            _report_failure(endpoint, token, file_id, lease_id, str(e))
            return
        finally:
            _clear_dir(frame_dir)

    duration = info.container_duration_s or audio_duration or info.audio_duration_s
    spoken = sum(len(s["text"]) for s in segments)
    log.info(
        "worker: %s container=%.1fs audio=%.1fs segments=%d chars=%d frames=%d/%d "
        "transcript=%s",
        job.get("filename", file_id), info.container_duration_s, audio_duration,
        len(segments), spoken, len(frames), planned, transcript_source,
    )

    status, body = post(
        endpoint, f"/v1/files/{file_id}/ingest-result", token,
        {
            "lease_id": lease_id, "duration_s": duration, "segments": segments,
            "frames": frames, "frames_planned": planned,
            # What actually produced the text above, which is not always what
            # the claim offered — see `IngestResultRequest.transcript_source`.
            "transcript_source": transcript_source,
            "transcript_on_source_timeline": bool(segments),
        },
        timeout=RESULT_TIMEOUT_S,
    )
    if status != 200:
        log.warning("worker: result rejected for %s (%s): %s", file_id, status, body)


#: Seconds of lease held back from the visual pass so the result post has time
#: to land. Posting a transcript and 24 descriptions is a real request, and a
#: job that spends its last second describing has nowhere to put the answer.
LEASE_RESERVE_S = 120.0


def _frame_budget(
    job: dict, claimed_at: float, configured: float | None,
) -> float | None:
    """How long the visual pass may run, given what the lease has left.

    The configured budget is a ceiling, not an entitlement. Transcription has
    already spent some of the lease by the time this is called — a long video
    can spend most of it — so taking `FRAME_BUDGET_S` at face value is how the
    job gets swept out from under itself and retried until its attempts run
    out, doing the same thing every time.

    Returns 0.0 rather than a negative number when the lease is already spent;
    `describe_frames` treats that as "describe nothing", so the transcript
    still gets posted instead of the whole job being lost.
    """
    lease_s = float(job.get("lease_seconds") or 0)
    if lease_s <= 0:
        return configured

    remaining = lease_s - (time.monotonic() - claimed_at) - LEASE_RESERVE_S
    remaining = max(0.0, remaining)
    if configured is None:
        return remaining
    if remaining < configured:
        log.info(
            "worker: visual budget cut to %.0fs by the lease (configured %.0fs)",
            remaining, configured,
        )
    return min(configured, remaining)


def _visual_pass(
    source: Path,
    frame_dir: Path,
    job: dict,
    *,
    endpoint: str,
    token: str,
    budget_s: float | None,
    segments: list[dict] | None = None,
) -> tuple[list[dict], int]:
    """Sample, thin, and describe. Returns `(descriptions, planned)`.

    The settings arrive on the claim rather than from this container's
    environment, so `kb.video.*` stays the single source of truth and a
    threshold being calibrated against real footage takes effect on the next
    job instead of the next worker restart.

    `segments` is the transcript, and this is the reason the audio pass runs
    first even though the two are otherwise independent: a keyframe is
    described with the speech that was playing over it as context, so the model
    can tell a slide being read aloud from a backdrop nobody mentions. It is
    optional — a silent video describes its frames with no hint at all.
    """
    settings = job.get("frames") or {}
    interval_s = float(settings.get("interval_s", 30.0))

    sampled = extract_frames(
        source, frame_dir,
        interval_s=interval_s,
        max_width=int(settings.get("max_width", 1280)),
    )
    if not sampled:
        return [], 0

    keyframes = select_frames(
        sampled,
        min_distance=int(settings.get("dedup_distance", 8)),
        limit=int(settings.get("keyframes_max", 24)),
        interval_s=interval_s,
    )
    log.info(
        "worker: %s keyframes %d of %d sampled frames",
        job["file_id"], len(keyframes), len(sampled),
    )
    return describe_frames(
        keyframes, user=str(job["user"]), post=post,
        endpoint=endpoint, token=token, budget_s=budget_s,
        segments=segments,
    )


def _clear_dir(path: Path) -> None:
    """Remove extracted frames. They are an intermediate, like the wav.

    A 24-frame set is a couple of megabytes; left behind for every job they
    accumulate inside the container, where nobody would think to look.
    """
    if not path.exists():
        return
    for child in path.iterdir():
        child.unlink(missing_ok=True)
    path.rmdir()


def _report_failure(
    endpoint: str, token: str, file_id: str, lease_id: str, reason: str,
) -> None:
    log.warning("worker: job %s failed: %s", file_id, reason)
    status, body = post(
        endpoint, f"/v1/files/{file_id}/ingest-failed", token,
        {"lease_id": lease_id, "reason": reason},
    )
    if status != 200:
        log.warning("worker: failure report rejected (%s): %s", status, body)


def run(
    *, endpoint: str, token: str, poll_seconds: int, work_dir: Path,
    once: bool = False, model_size: str = DEFAULT_MODEL,
    budget_s: float | None = None, frame_budget_s: float | None = DEFAULT_BUDGET_S,
) -> int:
    stopping = Stopping()
    stopping.install()
    work_dir.mkdir(parents=True, exist_ok=True)
    log.info(
        "worker: polling %s every %ds (whisper=%s, budget=%s, OCR=enabled)",
        endpoint, poll_seconds, model_size,
        f"{budget_s:.0f}s" if budget_s else "none",
    )

    idle_logged = False
    while not stopping.requested:
        try:
            status, job = post(endpoint, "/v1/files/jobs/claim", token, None)
        except OSError as e:
            # Audrey restarting is normal and must not kill the worker.
            log.warning("worker: claim failed (%s), retrying in %ds", e, poll_seconds)
            stopping.wait(poll_seconds)
            continue

        if status == 204 or not job:
            # An idle queue is the steady state. Log the transition into idle
            # once, not every poll — otherwise the log is useless at 10s.
            if not idle_logged:
                log.info("worker: queue empty, waiting")
                idle_logged = True
            if once:
                return 0
            stopping.wait(poll_seconds)
            continue

        if status != 200:
            log.error("worker: claim rejected (%s): %s", status, job)
            if once:
                return 1
            stopping.wait(poll_seconds)
            continue

        idle_logged = False
        log.info("worker: claimed %s (attempt %s)", job.get("filename"), job.get("attempts"))
        handle_job(
            job, endpoint=endpoint, token=token, work_dir=work_dir,
            model_size=model_size, budget_s=budget_s,
            frame_budget_s=frame_budget_s,
        )
        if once:
            return 0

    log.info("worker: stopped")
    return 0


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    token = os.environ.get("KB_SERVICE_TOKEN", "")
    if not token:
        log.error("KB_SERVICE_TOKEN is unset — every claim would 401. Refusing to start.")
        return 2

    # The budget must sit inside the lease, or a slow transcription is swept
    # and re-claimed while still running — the same file transcribed twice,
    # concurrently, until its attempts run out. Default 80% of a 30-minute
    # lease; set both together if you change either.
    budget = float(os.environ.get("TRANSCRIBE_BUDGET_S", 24 * 60))
    frame_budget = float(os.environ.get("FRAME_BUDGET_S", DEFAULT_BUDGET_S))

    return run(
        endpoint=os.environ.get("AUDREY_ENDPOINT", DEFAULT_ENDPOINT),
        token=token,
        poll_seconds=int(os.environ.get("POLL_SECONDS", DEFAULT_POLL_SECONDS)),
        work_dir=Path(os.environ.get("WORK_DIR", Path(tempfile.gettempdir()) / "media-worker")),
        once=os.environ.get("ONCE", "") == "1",
        model_size=os.environ.get("WHISPER_MODEL", DEFAULT_MODEL),
        budget_s=budget if budget > 0 else None,
        frame_budget_s=frame_budget if frame_budget > 0 else None,
    )


if __name__ == "__main__":
    sys.exit(main())
