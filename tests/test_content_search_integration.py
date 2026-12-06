"""Canonical messages, files and saved reports flow through the native API."""

from __future__ import annotations

import io
import shutil
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from PIL import Image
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
