"""Canonical messages, files and saved reports flow through the native API."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from audrey.agent_runtime import AgentRuntime
from audrey.app_state import ApplicationStore
from audrey.auth import require_principal
from audrey.content_search import ContentSearchIndex
from audrey.content_search_service import ContentSearchService
from audrey.content_sources import ContentSourceReader
from audrey.kb.file_deletion import FileOperationLocks
from audrey.kb.uploads_db import UploadsDB
from audrey.kb.user_store import sanitize_user
from audrey.media import ocr
from audrey.routes import files as files_routes
from audrey.routes.app import router


async def test_actual_sources_search_open_delete_and_rebuild_without_model_or_embeddings(tmp_path):
    store = ApplicationStore(tmp_path / "app.sqlite")
    uploads = UploadsDB(tmp_path / "uploads.sqlite")
    root = tmp_path / "uploads"
    index = ContentSearchIndex(tmp_path / "search" / "index.sqlite")
    owner = await store.resolve_external_identity(
        provider="test",
        subject="alice",
        email="alice@example.com",
        display_name="Alice",
        role="user",
        auth_method="test",
    )
    service = ContentSearchService(store, ContentSourceReader(store, uploads, root), index)
    app = FastAPI()
    app.state.content_search = service
    app.include_router(router)
    app.dependency_overrides[require_principal] = lambda: owner
    try:
        conversation = await store.conversations.create(
            user_id=owner.user_id, title="Native conversation"
        )
        started = await store.conversations.begin_run(
            user_id=owner.user_id,
            conversation_id=conversation.conversation_id,
            user_content="A heliotrope decision saved in the message body.",
        )
        await store.conversations.finish_run(
            user_id=owner.user_id,
            run_id=started.run.run_id,
            outcome="succeeded",
            assistant_content="A saved acknowledgement.",
        )
        directory = root / sanitize_user(owner.storage_namespace)
        directory.mkdir(parents=True)
        (directory / "file-one.txt").write_text(
            "File body contains heliotrope evidence.", encoding="utf-8"
        )
        await uploads.record_upload(
            file_id="file-one",
            user=owner.storage_namespace,
            filename="source.txt",
            mime="text/plain",
            bytes_=44,
            kind="text",
            collection="unused",
            chunks=0,
            uploaded_at="2026-10-29T12:00:00Z",
        )
        await uploads.record_upload(
            file_id="pending-video",
            user=owner.storage_namespace,
            filename="pending.mp4",
            mime="video/mp4",
            bytes_=100,
            kind="video",
            collection="unused",
            chunks=0,
            uploaded_at="2026-10-29T12:00:00Z",
            status="pending",
        )
        task = await store.agents.create(
            user_id=owner.user_id, objective="A saved report", request_id="one"
        )

        async def execute(_task, stage):
            return f"Generated heliotrope {stage} report."

        assert await AgentRuntime(store.agents, execute).run_once()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            result = await client.get("/api/search", params={"q": "heliotrope"})
            assert result.status_code == 200, result.text
            assert result.json()["warnings"] == [] and not result.json()["partial"]
            items = result.json()["items"]
            assert {item["kind"] for item in items} == {"message", "file", "agent"}
            for item in items:
                source = await client.get(
                    "/api/search/source",
                    params={
                        "source_id": item["source_id"],
                        "revision": item["revision"],
                        "offset": item["offset"],
                    },
                )
                assert source.status_code == 200, source.text
                assert "heliotrope" in source.json()["text"]
            # Native delete fences take effect even before projection cleanup.
            await store.conversations.delete(
                user_id=owner.user_id, conversation_id=conversation.conversation_id
            )
            current = await store.agents.get(user_id=owner.user_id, task_id=task["id"])
            await store.agents.delete(
                user_id=owner.user_id, task_id=task["id"], expected_revision=current["revision"]
            )
            await uploads.request_file_deletion(
                "file-one", user=owner.storage_namespace, requested_at="2026-10-29T13:00:00Z"
            )
            result = await client.get("/api/search", params={"q": "heliotrope"})
            assert result.json()["items"] == []
            for item in items:
                assert (
                    await client.get(
                        "/api/search/source",
                        params={
                            "source_id": item["source_id"],
                            "revision": item["revision"],
                        },
                    )
                ).status_code == 404
            await service.purge_owner(owner.user_id)
            assert await index.list_sources(owner.user_id) == []
    finally:
        await service.stop()
        index.close()
        uploads.close()
        store.close()


def _write_pdf(path, page_texts):
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_reference = writer._add_object(font)
    for page_number, text in enumerate(page_texts, start=1):
        width = 1_000 if page_number == 3 else 612
        page = writer.add_blank_page(width=width, height=800)
        if not text:
            continue
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_reference}),
        })
        stream = DecodedStreamObject()
        lines = "\n".join(f"({line}) Tj T*" for line in text.splitlines())
        stream.set_data(f"BT /F1 12 Tf 14 TL 40 700 Td\n{lines}\nET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


async def test_pdf_search_opens_the_canonical_physical_page_and_revalidates_the_locator(tmp_path):
    store = ApplicationStore(tmp_path / "app.sqlite")
    uploads = UploadsDB(tmp_path / "uploads.sqlite")
    root = tmp_path / "uploads"
    index = ContentSearchIndex(tmp_path / "index.sqlite")
    owner = await store.resolve_external_identity(
        provider="test",
        subject="alice",
        email="alice@example.com",
        display_name="Alice",
        role="user",
        auth_method="test",
    )

    async def rank(_owner, query, passages):
        marker = "project outline" if query == "site overview" else "iridescent beryl"
        return [i for i, passage in enumerate(passages) if marker in passage]

    service = ContentSearchService(
        store,
        ContentSourceReader(store, uploads, root),
        index,
        semantic_rankers={"document": SimpleNamespace(rank=rank)},
    )
    app = FastAPI()
    app.state.content_search = service
    app.state.uploads_db = uploads
    app.state.file_operation_locks = FileOperationLocks()
    app.state.cfg = SimpleNamespace(raw={"kb": {"upload_root": str(root)}})
    app.include_router(router)
    app.dependency_overrides[require_principal] = lambda: owner
    try:
        directory = root / sanitize_user(owner.storage_namespace)
        directory.mkdir(parents=True)
        pdf_path = directory / "pdf-one.pdf"
        _write_pdf(pdf_path, [
            "Contents and project outline.",
            "",
            "The inspector found cinnabar.\n"
            + "Field notes describe the specimens and sample boxes.\n" * 9
            + "The last clue is iridescent beryl.",
        ])
        pdf_path.with_suffix(".summary.txt").write_text(
            "Cinnabar cinnabar cinnabar. Generated overview of the document.", encoding="utf-8",
        )
        plain_path = directory / "text-one.txt"
        plain_path.write_text("The plain text mentions pyrite.", encoding="utf-8")
        legacy_path = directory / "legacy.pdf"
        _write_pdf(legacy_path, ["", "", ""])
        legacy_path.with_suffix(".ocr.txt").write_text(
            "--- Page 3 ---\nThe legacy extraction mentions glimmerstone.", encoding="utf-8",
        )
        for file_id, path, filename, mime in (
            ("pdf-one", pdf_path, "summitbriefing.pdf", "application/pdf"),
            ("text-one", plain_path, "notes.txt", "text/plain"),
            ("legacy", legacy_path, "legacy.pdf", "application/pdf"),
        ):
            await uploads.record_upload(
                file_id=file_id,
                user=owner.storage_namespace,
                filename=filename,
                mime=mime,
                bytes_=path.stat().st_size,
                kind="text",
                collection="unused",
                chunks=0,
                uploaded_at="2026-10-29T12:00:00Z",
            )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            result = await client.get("/api/search", params={"q": "cinnabar", "kind": "file"})
            assert result.status_code == 200, result.text
            hit, summary = result.json()["items"]
            assert hit["target"]["artifact"] == "text"
            assert summary["target"]["artifact"] == "summary"
            assert "location" not in summary
            # The first excerpt starts on page 1. Navigation uses the actual term on page 3.
            assert hit["excerpt"].startswith("Contents and project outline.")
            anchor = hit["offset"] + hit["highlights"][0]["start"]
            assert anchor > hit["offset"]
            assert hit["location"] == {"kind": "pdf_page", "page": 3, "offset": anchor}
            source_params = {
                "source_id": hit["source_id"],
                "revision": hit["revision"],
                "offset": hit["offset"],
                "location_offset": anchor,
            }
            source = await client.get("/api/search/source", params=source_params)
            assert source.status_code == 200, source.text
            assert source.json()["location"] == hit["location"]
            assert source.json()["text"][anchor - source.json()["offset"]:].startswith("cinnabar")

            # The landscape page is distinguishable from the first page's portrait PNG.
            if all(shutil.which(tool) for tool in ("pdfinfo", "pdftoppm")):
                file_id = source.json()["target"]["file_id"]
                page = source.json()["location"]["page"]
                preview = await client.get(f"/api/files/{file_id}/preview/pages/{page}")
                assert preview.status_code == 200, preview.text
                assert preview.headers["content-type"] == "image/png"
                with Image.open(io.BytesIO(preview.content)) as picture:
                    assert picture.size == (1600, 1280)

            related = await client.get(
                "/api/search", params={"q": "bluish gemstone", "kind": "file", "mode": "semantic"},
            )
            assert related.status_code == 200, related.text
            [passage] = related.json()["items"]
            assert passage["match_kind"] == "semantic"
            assert "iridescent beryl" in passage["excerpt"]
            assert passage["location"] == {
                "kind": "pdf_page", "page": 3, "offset": passage["offset"],
            }
            crossing = await client.get(
                "/api/search", params={"q": "site overview", "kind": "file", "mode": "semantic"},
            )
            assert crossing.status_code == 200, crossing.text
            [crossing_hit] = crossing.json()["items"]
            assert crossing_hit["match_kind"] == "semantic"
            assert "cinnabar" in crossing_hit["excerpt"]
            assert "location" not in crossing_hit

            for query in ("summitbriefing", "pyrite", "glimmerstone"):
                plain = await client.get("/api/search", params={"q": query, "kind": "file"})
                assert plain.status_code == 200, plain.text
                plain_hits = plain.json()["items"]
                assert plain_hits and all("location" not in other_hit for other_hit in plain_hits)

            _write_pdf(pdf_path, ["The revised copy moves cinnabar to page one."])
            stale = await client.get("/api/search/source", params=source_params)
            assert stale.status_code == 409, stale.text
            assert "location" not in stale.json()

            await uploads.request_file_deletion(
                "pdf-one", user=owner.storage_namespace, requested_at="2026-10-29T13:00:00Z",
            )
            deleted = await client.get("/api/search/source", params=source_params)
            assert deleted.status_code == 404, deleted.text
            assert "location" not in deleted.json()
    finally:
        await service.stop()
        index.close()
        uploads.close()
        store.close()


@pytest.mark.skipif(not all(shutil.which(tool) for tool in ("pdfinfo", "pdftoppm")), reason="Poppler required")
async def test_scanned_pdf_search_opens_the_physical_page_after_worker_handoff(tmp_path, monkeypatch):
    store = ApplicationStore(tmp_path / "app.sqlite")
    uploads = UploadsDB(tmp_path / "uploads.sqlite")
    root = tmp_path / "uploads"
    index = ContentSearchIndex(tmp_path / "index.sqlite")
    owner = await store.resolve_external_identity(
        provider="test", subject="scans", email="scans@example.com", display_name="Scans",
        role="user", auth_method="test",
    )
    service = ContentSearchService(store, ContentSourceReader(store, uploads, root), index)
    app = FastAPI()
    app.state.content_search = service
    app.state.uploads_db = uploads
    app.state.file_operation_locks = FileOperationLocks()
    app.state.qdrant = app.state.text_embedder = object()
    test_token = "ocr-test-service-token"  # noqa: S105
    app.state.cfg = SimpleNamespace(
        raw={"kb": {"upload_root": str(root)}}, env=SimpleNamespace(kb_service_token=test_token),
    )
    app.include_router(router)
    app.include_router(files_routes.router)
    app.dependency_overrides[require_principal] = lambda: owner

    async def collections(*_args):
        return "test-text", "test-image"

    async def ingest(_text, **_kwargs):
        return 1

    async def summary(*_args, **_kwargs):
        return "", 0

    monkeypatch.setattr(files_routes, "ensure_user_collections", collections)
    monkeypatch.setattr(files_routes, "ingest_user_text_content", ingest)
    monkeypatch.setattr(files_routes, "_store_document_summary", summary)
    try:
        directory = root / sanitize_user(owner.storage_namespace)
        directory.mkdir(parents=True)
        scan = directory / "scan.pdf"
        first_page = Image.new("RGB", (720, 960), "white")
        blank_page = Image.new("RGB", (720, 960), "white")
        last_page = Image.new("RGB", (960, 720), "white")
        ImageDraw.Draw(first_page).text((50, 50), "Scanned field notes", fill="black", font=ImageFont.load_default(42))
        ImageDraw.Draw(last_page).text((50, 50), "The copper marigold", fill="black", font=ImageFont.load_default(42))
        Image.init()  # The PDF writer uses Pillow's registered JPEG encoder.
        first_page.save(scan, save_all=True, append_images=[blank_page, last_page])

        # Use real Poppler page rendering either way. A laptop without the
        # OCR executable can still test the exact worker-to-Search handoff.
        if shutil.which("tesseract") is None:
            actual_run, actual_binary = ocr._run, ocr._binary
            monkeypatch.setattr(ocr, "_binary", lambda name: name if name == "tesseract" else actual_binary(name))

            def recognize(command, *, deadline):
                if command[0] != "tesseract":
                    return actual_run(command, deadline=deadline)
                with Image.open(command[1]) as raster:
                    rows = {"page-00001": "Scanned field notes", "page-00003": "The copper marigold"}
                    assert (raster.width > raster.height) == (Path(command[1]).stem == "page-00003")
                return subprocess.CompletedProcess(command, 0, stdout=rows.get(Path(command[1]).stem, ""), stderr="")

            monkeypatch.setattr(ocr, "_run", recognize)
        ocr_result = ocr.ocr_pdf(scan, tmp_path / "render", dpi=150)
        assert ocr_result.pages == 3
        assert [page for page, _, _ in ocr_result.page_spans] == [1, 3]
        await uploads.record_upload(
            file_id="scan", user=owner.storage_namespace, filename="scanned-notes.pdf",
            mime="application/pdf", bytes_=scan.stat().st_size, kind="text", collection="",
            chunks=0, status="pending", uploaded_at="2026-12-09T12:00:00Z",
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
        ) as client:
            service_headers = {"X-Audrey-Service-Token": test_token}
            claim = await client.post("/v1/files/jobs/claim", headers=service_headers)
            assert claim.status_code == 200, claim.text
            completed = await client.post(
                "/v1/files/scan/ocr-result", headers=service_headers,
                json={
                    "lease_id": claim.json()["lease_id"], "text": ocr_result.text, "pages": ocr_result.pages,
                    "language": ocr_result.language, "page_spans": ocr_result.page_spans,
                    "source_stamp": ocr_result.source_stamp,
                },
            )
            assert completed.status_code == 200, completed.text
            assert scan.with_suffix(".ocr.pages.json").is_file()
            result = await client.get("/api/search", params={"q": "marigold", "kind": "file"})
            assert result.status_code == 200, result.text
            [hit] = result.json()["items"]
            anchor = ocr_result.text.lower().index("marigold")
            assert hit["location"] == {"kind": "pdf_page", "page": 3, "offset": anchor}
            source_params = {
                "source_id": hit["source_id"], "revision": hit["revision"],
                "offset": hit["offset"], "location_offset": anchor,
            }
            opened = await client.get("/api/search/source", params=source_params)
            assert opened.status_code == 200, opened.text
            assert opened.json()["location"] == hit["location"]
            preview = await client.get("/api/files/scan/preview/pages/3")
            assert preview.status_code == 200, preview.text
            with Image.open(io.BytesIO(preview.content)) as picture:
                assert picture.width > picture.height

            replacement = directory / "replacement.pdf"
            shutil.copyfile(scan, replacement)
            replacement.replace(scan)
            stale = await client.get("/api/search/source", params=source_params)
            assert stale.status_code == 409, stale.text
            fresh = await service.reader.resolve(owner.user_id, owner.storage_namespace, hit["source_id"])
            assert fresh is not None
            current = await client.get("/api/search/source", params={**source_params, "revision": fresh.revision})
            assert current.status_code == 200, current.text
            assert "location" not in current.json()
            assert "marigold" in current.json()["text"].lower()
    finally:
        await service.stop()
        index.close()
        uploads.close()
        store.close()


async def test_transcript_search_opens_the_owned_current_media_timestamp(tmp_path):
    store = ApplicationStore(tmp_path / "app.sqlite")
    uploads = UploadsDB(tmp_path / "uploads.sqlite")
    root = tmp_path / "uploads"
    index = ContentSearchIndex(tmp_path / "index.sqlite")
    media = Path(__file__).parent / "fixtures" / "silent.mp4"
    first = "Café is the first landmark. 🌱"
    second = "A copper marigold is by the west steps."
    transcript = f"[00:00:00] {first}\n[00:00:03] {second}\n"
    first_offset = transcript.index(first)
    second_offset = transcript.index(second)
    timing = {
        "text_sha256": hashlib.sha256(transcript.encode()).hexdigest(),
        "spans": [
            [first_offset, first_offset + len(first), 0.0],
            [second_offset, second_offset + len(second), 3.25],
        ],
    }
    anchor = transcript.index("marigold")
    owner, other = [
        await store.resolve_external_identity(
            provider="test", subject=name, email=f"{name}@example.com",
            display_name=name, role="user", auth_method="test",
        )
        for name in ("alice", "bob")
    ]
    current = owner
    service = ContentSearchService(store, ContentSourceReader(store, uploads, root), index)
    app = FastAPI()
    app.state.content_search = service
    app.include_router(router)
    app.dependency_overrides[require_principal] = lambda: current
    try:
        directory = root / sanitize_user(owner.storage_namespace)
        directory.mkdir(parents=True)
        for file_id, timings in (
            ("mapped", timing),
            ("legacy", None),
            ("bad-digest", {**timing, "text_sha256": "0" * 64}),
            ("bad-spans", {**timing, "spans": [timing["spans"][0], *timing["spans"]]}),
            ("reclaimed", timing),
        ):
            video = directory / f"{file_id}.mp4"
            shutil.copyfile(media, video)
            video.with_suffix(".transcript.txt").write_text(transcript, encoding="utf-8")
            if timings is not None:
                video.with_suffix(".transcript.timing.json").write_text(
                    json.dumps(timings), encoding="utf-8",
                )
            await uploads.record_upload(
                file_id=file_id, user=owner.storage_namespace, filename=video.name,
                mime="video/mp4", bytes_=video.stat().st_size, kind="video",
                collection="unused", chunks=1, uploaded_at="2026-12-01T12:00:00Z",
            )
            if file_id == "reclaimed":
                video.unlink()
                assert await uploads.mark_source_freed(
                    file_id, freed_at="2026-12-01T13:00:00Z",
                )
        for suffix in ("summary.txt", "frames.txt"):
            (directory / f"mapped.{suffix}").write_text(
                "Generated notes mention a copper marigold.", encoding="utf-8",
            )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
        ) as client:
            result = await client.get("/api/search", params={"q": "marigold", "kind": "file"})
            assert result.status_code == 200, result.text
            items = {item["source_id"]: item for item in result.json()["items"]}
            hit = items.pop("file:mapped:transcript")
            assert hit["offset"] + hit["highlights"][0]["start"] == anchor
            assert hit["location"] == {"kind": "media_time", "seconds": 3.25, "offset": anchor}
            assert set(items) == {
                "file:mapped:summary", "file:mapped:visual", "file:legacy:transcript",
                "file:bad-digest:transcript", "file:bad-spans:transcript",
                "file:reclaimed:transcript",
            }
            assert all("location" not in item for item in items.values())
            assert items["file:reclaimed:transcript"]["availability"] == "text_only"
            source_params = {
                "source_id": hit["source_id"],
                "revision": hit["revision"],
                "offset": hit["offset"],
                "location_offset": anchor,
            }
            opened = await client.get("/api/search/source", params=source_params)
            assert opened.status_code == 200, opened.text
            assert opened.json()["location"] == hit["location"]
            prefix = await client.get(
                "/api/search/source", params={**source_params, "location_offset": second_offset - 2},
            )
            assert prefix.status_code == 200, prefix.text
            assert "location" not in prefix.json()

            current = other
            foreign = await client.get("/api/search/source", params=source_params)
            assert foreign.status_code == 404, foreign.text
            assert "location" not in foreign.json()
            current = owner

            # Replacing the original invalidates the locator even when the transcript is unchanged.
            replacement = directory / "replacement.mp4"
            shutil.copyfile(media, replacement)
            replacement.replace(directory / "mapped.mp4")
            stale = await client.get("/api/search/source", params=source_params)
            assert stale.status_code == 409, stale.text
            assert "location" not in stale.json()
    finally:
        await service.stop()
        index.close()
        uploads.close()
        store.close()
