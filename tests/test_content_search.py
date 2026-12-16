"""Local FTS projection bounds, source replacement and trustworthy text offsets."""

from __future__ import annotations

import hashlib
import sqlite3
import stat
from dataclasses import replace
from datetime import date

import pytest

from audrey import content_search
from audrey.content_search import (
    CHUNK_CHARS,
    EXCERPT_CHARS,
    ContentSearchIndex,
    ContentSearchQueryError,
    ContentSearchQuotaError,
    ContentSearchUnavailableError,
    SearchDocument,
)


def document(**changes):
    return replace(
        SearchDocument(
            owner_id="alice",
            source_id="message:one",
            kind="message",
            revision=1,
            title="History notes",
            text="A timeline of crusades and their aftermath.",
            updated_at="2026-10-29T20:00:00Z",
            target={"type": "message", "message_id": "one"},
        ),
        **changes,
    )


@pytest.fixture
def index(tmp_path):
    projection = ContentSearchIndex(tmp_path / "search" / "content.sqlite")
    yield projection
    projection.close()


async def test_content_search_returns_native_identity_metadata_and_exact_excerpt(index):
    source = document(private_required=True, availability="retained_text")
    await index.replace_source(source)
    [result] = await index.search("alice", "crusades")
    assert result["source_id"] == source.source_id
    assert result["owner_id"] == "alice"
    assert result["revision"] == 1
    assert result["target"] == source.target
    assert result["private_required"] is True
    assert result["availability"] == "retained_text"
    assert result["body_hash"] == hashlib.sha256(source.text.encode()).hexdigest()
    start = result["offset"]
    assert source.text[start : start + len(result["excerpt"])] == result["excerpt"]
    assert [result["excerpt"][r["start"] : r["end"]] for r in result["highlights"]] == ["crusades"]


async def test_replacement_removes_old_tokens_and_updates_revision_and_target(index):
    await index.replace_source(document())
    updated = document(
        revision="new-revision",
        title="Changed title",
        text="Trade across oceans.",
        target={"type": "message", "message_id": "one", "revision": "new"},
    )
    await index.replace_source(updated)
    assert await index.search("alice", "crusades") == []
    [result] = await index.search("alice", "oceans")
    assert result["revision"] == "new-revision"
    assert result["target"] == updated.target
    assert result["title"] == updated.title
    assert len(await index.list_sources("alice")) == 1


async def test_removal_is_idempotent_and_does_not_delete_another_owner(index):
    await index.replace_source(document())
    await index.replace_source(document(owner_id="bob"))
    await index.remove_source("alice", "message:one")
    await index.remove_source("alice", "message:one")
    assert await index.search("alice", "crusades") == []
    assert await index.list_sources("alice") == []
    assert len(await index.search("bob", "crusades")) == 1


async def test_owner_filter_applies_before_candidate_page(index):
    for number in range(5):
        await index.replace_source(document(owner_id="bob", source_id=f"bob:{number}"))
    await index.replace_source(document())
    [result] = await index.search("alice", "crusades", limit=1)
    assert result["owner_id"] == "alice"
    assert await index.search("unknown", "crusades") == []


async def test_owner_reconciliation_inventory_and_atomic_cleanup(index):
    await index.replace_source(document())
    await index.replace_source(document(source_id="agent:one", kind="agent"))
    await index.replace_source(document(owner_id="bob"))
    assert await index.list_owners() == ["alice", "bob"]
    await index.remove_owner("alice")
    await index.remove_owner("alice")
    assert await index.list_owners() == ["bob"]
    assert await index.list_sources("alice") == []
    assert await index.search("alice", "crusades") == []
    assert len(await index.search("bob", "crusades")) == 1


async def test_owner_inventory_limit_is_also_enforced_on_writes(index, monkeypatch):
    monkeypatch.setattr(content_search, "MAX_OWNERS", 1)
    await index.replace_source(document())
    with pytest.raises(ContentSearchQuotaError):
        await index.replace_source(document(owner_id="bob"))
    assert await index.list_owners() == ["alice"]


async def test_kind_project_and_archive_filters(index):
    await index.replace_source(document(project_id="public-project"))
    await index.replace_source(
        document(
            source_id="file:one",
            kind="file",
            project_id="private-project",
            archived=True,
            private_required=True,
        )
    )
    await index.replace_source(document(source_id="agent:one", kind="agent"))
    assert len(await index.search("alice", "crusades")) == 2
    [file] = await index.search(
        "alice", "crusades", kind="file", archived=True, project_id="private-project"
    )
    assert file["source_id"] == "file:one"
    assert file["private_required"] is True
    assert await index.search("alice", "crusades", project_id="missing") == []
    assert len(await index.search("alice", "crusades", archived=None)) == 3


@pytest.mark.parametrize("query", ["alpha OR beta", 'alpha "OR" beta', "{alpha} OR (beta)"])
async def test_fts_syntax_is_treated_as_literal_terms(index, query):
    await index.replace_source(document(source_id="literal", text="alpha or beta"))
    await index.replace_source(document(source_id="other", text="alpha"))
    await index.replace_source(document(source_id="third", text="beta"))
    results = await index.search("alice", query)
    assert [result["source_id"] for result in results] == ["literal"]


async def test_user_text_cannot_supply_fts_column_or_sql_expression(index):
    await index.replace_source(document())
    assert await index.search("alice", "owner_key: bob OR 1=1 --") == []
    assert await index.search("alice", 'crusades"; DROP TABLE search_sources; --') == []
    assert len(await index.list_sources("alice")) == 1


@pytest.mark.parametrize("query", ["", "   ", "*", "a" * 257, "one " * 13, "word\x00other"])
async def test_query_bounds_are_rejected_before_fts_execution(index, query):
    with pytest.raises(ContentSearchQueryError):
        await index.search("alice", query)


@pytest.mark.parametrize(
    "filters",
    [
        {"kind": "tool"},
        {"project_id": ""},
        {"archived": "false"},
        {"limit": 0},
        {"limit": 201},
        {"limit": True},
        {"offset": -1},
        {"offset": 10_001},
        {"offset": False},
    ],
)
async def test_filter_and_page_bounds(index, filters):
    with pytest.raises(ContentSearchQueryError):
        await index.search("alice", "crusades", **filters)


async def test_unicode_character_offsets_and_accent_highlights(index):
    text = "🌳 " * 2_500 + "The Café cafe\u0301 had a résumé. " + "end " * 300
    await index.replace_source(document(text=text))
    [result] = await index.search("alice", "cafe")
    assert result["offset"] > CHUNK_CHARS
    assert len(result["excerpt"]) <= EXCERPT_CHARS
    assert result["excerpt"] == text[result["offset"] : result["offset"] + len(result["excerpt"])]
    words = [result["excerpt"][r["start"] : r["end"]] for r in result["highlights"]]
    assert words == ["Café", "cafe\u0301"]


async def test_excerpt_is_plain_untrusted_text_with_ranges_not_html(index):
    text = '<script>alert("crusades")</script> <b>crusades</b>'
    await index.replace_source(document(text=text))
    [result] = await index.search("alice", "crusades")
    assert result["excerpt"] == text
    assert "<script>" in result["excerpt"]
    assert all(result["excerpt"][r["start"] : r["end"]] == "crusades" for r in result["highlights"])


async def test_long_sources_do_not_dominate_and_pages_are_distinct(index):
    await index.replace_source(document(source_id="long", text="crusades " * 5_000))
    for number in range(5):
        await index.replace_source(document(source_id=f"short:{number}"))
    first = await index.search("alice", "crusades", limit=3)
    second = await index.search("alice", "crusades", limit=3, offset=3)
    ids = [result["source_id"] for result in first + second]
    assert len(ids) == len(set(ids)) == 6


async def test_chunk_overlap_preserves_a_word_near_boundary(index):
    text = "padding " * 498 + "crusades " + "after " * 500
    await index.replace_source(document(text=text))
    [result] = await index.search("alice", "crusades")
    assert "crusades" in result["excerpt"]
    assert result["excerpt"] == text[result["offset"] : result["offset"] + len(result["excerpt"])]


async def test_title_is_searchable_even_when_body_is_empty(index):
    await index.replace_source(document(title="Crusades source", text=""))
    [result] = await index.search("alice", "crusades")
    assert result["title"] == "Crusades source"
    assert result["excerpt"] == ""
    assert result["offset"] == 0
    assert result["highlights"] == []


async def test_list_sources_is_bounded_metadata_and_retains_revision_type(index):
    await index.replace_source(document(revision="v2"))
    await index.replace_source(document(owner_id="bob"))
    [metadata] = await index.list_sources("alice")
    assert metadata["revision"] == "v2"
    assert "text" not in metadata
    assert "excerpt" not in metadata
    assert "body_hash" in metadata


_KNOWLEDGE_PROFILE = "a" * 64


def knowledge_document(**changes):
    return document(**{
        "source_id": "knowledge:one", "kind": "knowledge", "project_id": "project-one",
        "text": "🌳 a pear tree beside the sign", **changes,
    })


def report_document(**changes):
    return document(**{
        "source_id": "agent:report", "kind": "agent", "title": "Saved report",
        "text": "A report about rainfall", **changes,
    })


async def passage_matches(index, *, profile=_KNOWLEDGE_PROFILE, owner_id="alice", **filters):
    return await index.related_passage_vectors(owner_id, profile, [1.0, 0.0], **{
        "project_id": None, "archived": None, "since": None, "until": None, "exclude": set(),
        "kinds": ("knowledge",), "min_score": 0.5, **filters,
    })


async def test_knowledge_vectors_rank_owned_projects_in_one_embedding_profile(index):
    first = knowledge_document()
    older = knowledge_document(source_id="knowledge:earlier", project_id="project-two",
                               updated_at="2026-10-01T00:00:00Z")
    private = knowledge_document(source_id="knowledge:private", private_required=True)
    other = knowledge_document(owner_id="bob")
    for source in (first, older, private, other):
        await index.replace_source(source)

    pending = await index.passage_source_to_embed("alice", _KNOWLEDGE_PROFILE, kind="knowledge")
    assert pending["source_id"] == older.source_id and "text" not in pending
    assert await index.replace_passage_vectors(first, _KNOWLEDGE_PROFILE, [
        (0, 3, [1.0, 1.0]), (4, 7, [2.0, 0.0]),
    ])
    assert await index.replace_passage_vectors(older, _KNOWLEDGE_PROFILE, [(2, 5, [2.0, 1.0])])
    assert await index.replace_passage_vectors(other, _KNOWLEDGE_PROFILE, [(0, 3, [1.0, 0.0])])
    assert not await index.replace_passage_vectors(private, _KNOWLEDGE_PROFILE, [(0, 3, [1.0, 0.0])])
    assert await index.passage_source_to_embed("alice", _KNOWLEDGE_PROFILE, kind="knowledge") is None
    assert await passage_matches(index) == [(first.source_id, "1", 4, 7), (older.source_id, "1", 2, 5)]
    assert await passage_matches(index, owner_id="bob") == [(other.source_id, "1", 0, 3)]
    assert await passage_matches(index, project_id=older.project_id) == [(older.source_id, "1", 2, 5)]
    assert await passage_matches(index, since=date(2026, 10, 10)) == [(first.source_id, "1", 4, 7)]
    assert await passage_matches(index, exclude={first.source_id}) == [(older.source_id, "1", 2, 5)]
    assert await passage_matches(index, profile="b" * 64) == []


async def test_knowledge_vectors_require_current_projection_and_are_removed_with_owner(index):
    source = knowledge_document()
    await index.replace_source(source)
    vectors = [(0, 3, [1.0, 0.0])]
    assert await index.replace_passage_vectors(source, _KNOWLEDGE_PROFILE, vectors)
    with pytest.raises(ContentSearchQueryError):
        await index.replace_passage_vectors(source, _KNOWLEDGE_PROFILE, [(0, 3, [1.0, float("nan")])])
    assert await passage_matches(index) == [(source.source_id, "1", 0, 3)]

    updated = replace(source, text="Updated text with the same revision")
    await index.replace_source(updated)
    assert not await index.replace_passage_vectors(source, _KNOWLEDGE_PROFILE, vectors)
    assert await passage_matches(index) == []
    assert await index.replace_passage_vectors(updated, _KNOWLEDGE_PROFILE, vectors)
    await index.remove_owner("alice")
    assert not await index.replace_passage_vectors(updated, _KNOWLEDGE_PROFILE, vectors)
    assert await passage_matches(index) == []


async def test_full_knowledge_vector_allowance_preserves_existing_projection(index, monkeypatch):
    original = knowledge_document()
    pending = knowledge_document(source_id="knowledge:pending")
    await index.replace_source(original)
    await index.replace_source(pending)
    vectors = [(0, 3, [1.0, 0.0])]
    assert await index.replace_passage_vectors(original, _KNOWLEDGE_PROFILE, vectors)
    byte_cost = index._connection.execute("SELECT byte_cost FROM search_knowledge_vectors").fetchone()[0]
    monkeypatch.setattr(content_search, "_MAX_OWNER_PASSAGE_VECTOR_BYTES", byte_cost)
    assert await index.passage_source_to_embed("alice", _KNOWLEDGE_PROFILE, kind="knowledge") is None
    assert not await index.replace_passage_vectors(pending, _KNOWLEDGE_PROFILE, vectors)
    new_profile = "b" * 64
    assert (await index.passage_source_to_embed("alice", new_profile, kind="knowledge"))["source_id"] == original.source_id
    assert not await index.replace_passage_vectors(original, new_profile, [*vectors, (4, 7, [1.0, 0.0])])
    assert await passage_matches(index) == [(original.source_id, "1", 0, 3)]
    assert await index.replace_passage_vectors(original, new_profile, vectors)
    assert await passage_matches(index) == []
    assert await passage_matches(index, profile=new_profile) == [(original.source_id, "1", 0, 3)]


async def test_agent_passage_vectors_cover_report_tails_and_follow_source_changes(tmp_path):
    path = tmp_path / "search.sqlite"
    tail = "🪶 an exact landmark for the saved report"
    report = report_document(text="x" * 63_500 + tail)
    index = ContentSearchIndex(path)
    try:
        await index.replace_source(report)
        with pytest.raises(ContentSearchQueryError):
            await index.replace_passage_vectors(report, _KNOWLEDGE_PROFILE, [(0, 601, [0.0, 1.0])])
        windows = [(offset, 600, [0.0, 1.0]) for offset in range(0, 63_000, 500)]
        windows.extend([(63_000, 500, [0.0, 1.0]), (63_500, len(tail), [1.0, 0.0])])
        assert len(windows) == content_search.PASSAGE_WINDOW_LIMITS["agent"]
        assert await index.replace_passage_vectors(report, _KNOWLEDGE_PROFILE, windows)
        with pytest.raises(ContentSearchQueryError):
            await index.replace_passage_vectors(report, _KNOWLEDGE_PROFILE, [*windows, (1, 2, [1.0, 0.0])])
    finally:
        index.close()

    reopened = ContentSearchIndex(path)
    try:
        assert await passage_matches(reopened, kinds=("agent",)) == [(report.source_id, "1", 63_500, len(tail))]
        moved = replace(report, revision=2, project_id="project-two")
        await reopened.replace_source(moved)
        assert not await reopened.replace_passage_vectors(report, _KNOWLEDGE_PROFILE, windows)
        assert await passage_matches(reopened, kinds=("agent",)) == []
        assert await reopened.replace_passage_vectors(moved, _KNOWLEDGE_PROFILE, windows)
        assert await passage_matches(reopened, kinds=("agent",), project_id="project-one") == []
        assert await passage_matches(reopened, kinds=("agent",), project_id="project-two") == [
            (report.source_id, "2", 63_500, len(tail)),
        ]
        await reopened.remove_source("alice", report.source_id)
        assert await passage_matches(reopened, kinds=("agent",)) == []
    finally:
        reopened.close()


async def test_passage_vector_scope_and_quotas_are_separate_per_kind(index, monkeypatch):
    standalone = report_document(source_id="agent:standalone", archived=True)
    private = report_document(source_id="agent:private", private_required=True, project_id="project-one")
    pending = report_document(source_id="agent:other", project_id="project-one")
    other_owner = report_document(owner_id="bob")
    note = knowledge_document()
    for source in (standalone, private, pending, other_owner, note):
        await index.replace_source(source)

    assert (await index.passage_source_to_embed("alice", _KNOWLEDGE_PROFILE, kind="agent"))["source_id"] == (
        pending.source_id
    )
    assert (await index.passage_source_to_embed(
        "alice", _KNOWLEDGE_PROFILE, kind="agent", after=pending.source_id,
    ))["source_id"] == standalone.source_id
    vectors = [(0, 3, [1.0, 0.0])]
    assert await index.replace_passage_vectors(standalone, _KNOWLEDGE_PROFILE, vectors)
    assert not await index.replace_passage_vectors(private, _KNOWLEDGE_PROFILE, vectors)
    assert await index.replace_passage_vectors(other_owner, _KNOWLEDGE_PROFILE, [(4, 3, [1.0, 0.0])])
    byte_cost = index._connection.execute(
        "SELECT byte_cost FROM search_knowledge_vectors WHERE owner_id='alice'",
    ).fetchone()[0]
    monkeypatch.setattr(content_search, "_MAX_OWNER_PASSAGE_VECTOR_BYTES", byte_cost)
    assert await index.passage_source_to_embed("alice", _KNOWLEDGE_PROFILE, kind="agent") is None
    assert not await index.replace_passage_vectors(pending, _KNOWLEDGE_PROFILE, vectors)
    assert (await index.passage_source_to_embed("alice", _KNOWLEDGE_PROFILE, kind="knowledge"))["source_id"] == (
        note.source_id
    )
    assert await index.replace_passage_vectors(note, _KNOWLEDGE_PROFILE, vectors)
    assert await passage_matches(index, kinds=("agent", "knowledge")) == [
        (standalone.source_id, "1", 0, 3), (note.source_id, "1", 0, 3),
    ]
    assert await passage_matches(index, kinds=("agent", "knowledge"), archived=False) == [(note.source_id, "1", 0, 3)]
    assert await passage_matches(index, kinds=("agent",), owner_id="bob") == [(other_owner.source_id, "1", 4, 3)]


async def test_passage_backfill_preflights_windows_and_credits_replaced_vectors(index, monkeypatch):
    long_report = report_document(source_id="agent:a", text="word " * 1200)
    short_report = report_document(source_id="agent:b")
    for source in (long_report, short_report):
        await index.replace_source(source)

    vector = [1.0] + [0.0] * 31
    row_cost = 4 * len(vector) + len(short_report.source_id) + len(short_report.owner_id) + len(_KNOWLEDGE_PROFILE) + 64
    monkeypatch.setattr(content_search, "_MAX_OWNER_PASSAGE_VECTOR_BYTES", row_cost)
    [without_width, with_width] = [
        await index.passage_source_to_embed("alice", _KNOWLEDGE_PROFILE, kind="agent", dimensions=dimensions)
        for dimensions in (None, len(vector))
    ]
    assert without_width["source_id"] == long_report.source_id
    assert with_width["source_id"] == short_report.source_id

    assert await index.replace_passage_vectors(short_report, _KNOWLEDGE_PROFILE, [(0, 3, vector)])
    assert await index.passage_source_to_embed("alice", _KNOWLEDGE_PROFILE, kind="agent", dimensions=32) is None
    replacement = await index.passage_source_to_embed("alice", "b" * 64, kind="agent", dimensions=32)
    assert replacement["source_id"] == short_report.source_id
    assert await index.passage_source_to_embed("alice", "b" * 64, kind="agent", dimensions=33) is None


async def test_exact_index_reclaims_passage_vectors_when_database_pages_are_full(index):
    source = knowledge_document(text="garden " * 500)
    await index.replace_source(source)
    vector = [1.0] + [0.0] * 8191
    assert await index.replace_passage_vectors(source, _KNOWLEDGE_PROFILE, [
        (offset, 100, vector) for offset in range(0, 1600, 100)
    ])
    report = report_document()
    await index.replace_source(report)
    assert await index.replace_passage_vectors(report, _KNOWLEDGE_PROFILE, [(0, 10, vector)])
    page_count = index._connection.execute("PRAGMA page_count").fetchone()[0]
    index._connection.execute(f"PRAGMA max_page_count={page_count}")

    await index.replace_source(document(text="crusades " + "longer " * 5000))

    assert [item["source_id"] for item in await index.search("alice", "crusades")] == ["message:one"]
    assert index._connection.execute("SELECT COUNT(*) FROM search_knowledge_vectors").fetchone()[0] == 0


async def test_existing_full_database_keeps_exact_search_without_optional_table(tmp_path, monkeypatch):
    path = tmp_path / "content.sqlite"
    original = ContentSearchIndex(path)
    await original.replace_source(document())
    original._connection.execute("DROP TABLE search_knowledge_vectors")
    original.close()

    class FullConnection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            if "CREATE TABLE IF NOT EXISTS search_knowledge_vectors" in sql:
                error = sqlite3.OperationalError("database or disk is full")
                error.sqlite_errorcode = sqlite3.SQLITE_FULL
                raise error
            return super().execute(sql, parameters)

    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connect(*args, **kwargs, factory=FullConnection))
    reopened = ContentSearchIndex(path)
    try:
        assert len(await reopened.search("alice", "crusades")) == 1
        assert await reopened.passage_source_to_embed("alice", _KNOWLEDGE_PROFILE, kind="knowledge") is None
        assert await passage_matches(reopened) == []
    finally:
        reopened.close()


async def test_reopen_preserves_index_and_external_content_deletes(tmp_path):
    path = tmp_path / "content.sqlite"
    first = ContentSearchIndex(path)
    await first.replace_source(document())
    note = knowledge_document()
    await first.replace_source(note)
    assert await first.replace_passage_vectors(note, _KNOWLEDGE_PROFILE, [(4, 7, [1.0, 0.0])])
    first.close()
    second = ContentSearchIndex(path)
    assert len(await second.search("alice", "crusades")) == 1
    assert await passage_matches(second) == [(note.source_id, "1", 4, 7)]
    await second.remove_source("alice", "message:one")
    assert await second.search("alice", "crusades") == []
    await second.remove_source("alice", note.source_id)
    assert await passage_matches(second) == []
    second.close()


async def test_storage_quota_failure_rolls_back_previous_source(index, monkeypatch):
    await index.replace_source(document(text="cat"))
    monkeypatch.setattr(content_search, "MAX_OWNER_CHARS", 4)
    with pytest.raises(ContentSearchQuotaError):
        await index.replace_source(document(text="longer", revision=2))
    [previous] = await index.search("alice", "cat")
    assert previous["revision"] == 1
    assert await index.search("alice", "longer") == []


async def test_owner_quota_does_not_block_different_owner(index, monkeypatch):
    monkeypatch.setattr(content_search, "MAX_OWNER_SOURCES", 1)
    await index.replace_source(document())
    with pytest.raises(ContentSearchQuotaError):
        await index.replace_source(document(source_id="second"))
    await index.replace_source(document(owner_id="bob"))
    assert len(await index.list_sources("bob")) == 1


async def test_source_size_is_rejected_without_replacing_existing_source(index, monkeypatch):
    await index.replace_source(document(text="cat"))
    monkeypatch.setattr(content_search, "MAX_SOURCE_CHARS", 5)
    with pytest.raises(ContentSearchQuotaError):
        await index.replace_source(document(text="longer"))
    assert len(await index.search("alice", "cat")) == 1


async def test_bad_metadata_never_creates_partial_source(index):
    with pytest.raises(ContentSearchQueryError):
        await index.replace_source(document(target={"bad": object()}))
    assert await index.list_sources("alice") == []


@pytest.mark.parametrize(
    "changes",
    [
        {"text": "invalid\ud800"},
        {"title": "invalid\ud800"},
        {"target": {"invalid": "\ud800"}},
        {"archived": "false"},
        {"private_required": 1},
        {"owner_id": "invalid\ud800"},
    ],
)
async def test_invalid_source_encoding_or_flags_does_not_break_next_transaction(index, changes):
    with pytest.raises(ContentSearchQueryError):
        await index.replace_source(document(**changes))
    await index.replace_source(document())
    assert len(await index.search("alice", "crusades")) == 1


async def test_closed_projection_fails_cleanly_and_close_is_idempotent(index):
    index.close()
    index.close()
    with pytest.raises(ContentSearchUnavailableError):
        await index.search("alice", "crusades")
    with pytest.raises(ContentSearchUnavailableError):
        await index.replace_source(document())


def test_fts5_unavailable_has_explicit_clean_failure(tmp_path, monkeypatch):
    connect = sqlite3.connect
    closed = []

    class NoFtsConnection(sqlite3.Connection):
        def executescript(self, sql):
            raise sqlite3.OperationalError("no such module: fts5")

        def close(self):
            closed.append(True)
            return super().close()

    monkeypatch.setattr(
        content_search.sqlite3,
        "connect",
        lambda *a, **kw: connect(*a, **kw, factory=NoFtsConnection),
    )
    with pytest.raises(ContentSearchUnavailableError, match="unavailable"):
        ContentSearchIndex(tmp_path / "unsupported.sqlite")
    assert closed == [True]


def test_unknown_projection_schema_requires_rebuild_without_touching_file(tmp_path):
    path = tmp_path / "future.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(
            "CREATE TABLE future_data (text); INSERT INTO future_data VALUES ('saved'); PRAGMA user_version=9;"
        )
    with pytest.raises(ContentSearchUnavailableError):
        ContentSearchIndex(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT text FROM future_data").fetchone()[0] == "saved"


async def test_projection_files_are_private_and_raw_deletion_is_enabled(tmp_path):
    path = tmp_path / "dedicated" / "index.sqlite"
    projection = ContentSearchIndex(path)
    try:
        await projection.replace_source(document(private_required=True))
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        for file in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
            if file.exists():
                assert stat.S_IMODE(file.stat().st_mode) == 0o600
        assert projection._connection.execute("PRAGMA secure_delete").fetchone()[0] == 1
        await projection.remove_owner("alice")
        wal = path.with_name(path.name + "-wal")
        assert not wal.exists() or wal.stat().st_size == 0
    finally:
        projection.close()


def test_existing_parent_permissions_are_preserved(tmp_path):
    parent = tmp_path / "shared"
    parent.mkdir(mode=0o755)
    original_mode = stat.S_IMODE(parent.stat().st_mode)
    projection = ContentSearchIndex(parent / "index.sqlite")
    projection.close()
    assert stat.S_IMODE(parent.stat().st_mode) == original_mode
