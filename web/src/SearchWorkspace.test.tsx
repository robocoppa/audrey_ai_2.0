import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SearchWorkspace } from "./SearchWorkspace";
import * as api from "./api";
import type { SearchResponse, SearchResult } from "./api";

function result(patch: Partial<SearchResult> = {}): SearchResult {
  return {
    id: "message:msg_first:0", source_id: "msg_first", kind: "message", revision: "3",
    title: "Project decisions", excerpt: "We chose the local storage option.",
    highlights: [{ start: 13, end: 18 }], offset: 100, updated_at: "2026-10-29T16:00:00Z",
    project_id: null, private_required: false, availability: "available",
    target: { kind: "message", conversation_id: "con_first", message_id: "msg_first", sequence: 20 },
    ...patch,
  };
}

function response(patch: Partial<SearchResponse> = {}): SearchResponse {
  return { items: [], next_cursor: null, partial: false, indexing: false, warnings: [], ...patch };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function search(query = "local storage") {
  fireEvent.change(screen.getByRole("searchbox", { name: "Search your content" }), { target: { value: query } });
  fireEvent.submit(screen.getByRole("search"));
}

beforeEach(() => {
  vi.spyOn(api, "listProjects").mockResolvedValue({ items: [], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 5000, max_files: 20 } });
  vi.spyOn(api, "searchContent").mockResolvedValue(response());
});

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

describe("SearchWorkspace", () => {
  it("waits for an explicit nonempty query before making a content request", async () => {
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    expect(screen.getByRole("heading", { name: "Search" })).toBeVisible();
    expect(screen.getByText("Your work, easier to find")).toBeVisible();
    expect(screen.getByRole("button", { name: "Search" })).toBeDisabled();
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "   " } });
    fireEvent.submit(screen.getByRole("search"));
    expect(api.searchContent).not.toHaveBeenCalled();
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "local storage" } });
    expect(api.searchContent).not.toHaveBeenCalled();
    fireEvent.submit(screen.getByRole("search"));
    expect(await screen.findByText("No matches found. Try fewer words or broader filters.")).toBeVisible();
    expect(api.searchContent).toHaveBeenCalledExactlyOnceWith("local storage", { kind: "all", project_id: undefined, archived: "all", since: undefined, until: undefined }, expect.any(AbortSignal));
  });

  it("opens the exact native message target and highlights matching text", async () => {
    const item = result();
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [item] }));
    const open = vi.fn();
    const { container } = render(<SearchWorkspace onOpenResult={open} />);
    search();
    fireEvent.click(await screen.findByRole("button", { name: "Open chat: Project decisions" }));
    expect(open).toHaveBeenCalledExactlyOnceWith(item);
    expect(container.querySelector("mark")).toHaveTextContent("local");
    expect(container.querySelector(".search-excerpt")).toHaveTextContent(item.excerpt);
  });

  it("requires explicit opt-in for related matches and opens their saved passages without a literal highlight", async () => {
    const exact = result();
    const related = result({ id: "related", title: "Storage design", excerpt: "We preserve records on site.", highlights: [], match_kind: "semantic" });
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [exact, related], semantic_available: true }));
    const open = vi.fn();
    const { container } = render(<SearchWorkspace onOpenResult={open} />);
    const toggle = screen.getByRole("checkbox", { name: "Include related matches" });
    expect(toggle).not.toBeChecked();
    fireEvent.click(toggle);
    expect(api.searchContent).not.toHaveBeenCalled();
    expect(toggle).toHaveAccessibleDescription(/Select a Private Project to look for related matches there/u);
    search();
    fireEvent.click(await screen.findByRole("button", { name: "Open chat: Storage design" }));
    expect(api.searchContent).toHaveBeenCalledWith("local storage", expect.objectContaining({ mode: "semantic" }), expect.any(AbortSignal));
    expect(open).toHaveBeenCalledExactlyOnceWith(related);
    expect(screen.getByText("Related match")).toBeVisible();
    expect(container.querySelectorAll("mark")).toHaveLength(1);
    expect(container.querySelector("mark")).toHaveTextContent("local");

    fireEvent.click(toggle);
    expect(api.searchContent).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Chats" }));
    await waitFor(() => expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ kind: "message", mode: "semantic" }), expect.any(AbortSignal)));
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [exact] }));
    search();
    await screen.findByRole("heading", { name: "Project decisions" });
    expect(api.searchContent).toHaveBeenCalledTimes(3);
    expect(vi.mocked(api.searchContent).mock.lastCall?.[1]?.mode).toBeUndefined();
    expect(screen.queryByText("Related match")).not.toBeInTheDocument();
  });

  it("retains exact results and their cursor when related matching is unavailable", async () => {
    vi.mocked(api.searchContent).mockResolvedValueOnce(response({ items: [result()], next_cursor: "fallback-cursor", semantic_available: false, partial: true }))
      .mockResolvedValueOnce(response({ items: [result({ id: "second", title: "Another saved result" })] }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "Include related matches" }));
    search();
    expect(await screen.findByText("Related matches are unavailable. Showing exact matches.")).toHaveAttribute("role", "status");
    expect(screen.queryByText(/Some saved content is not included/u)).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Project decisions" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Load more results" }));
    expect(await screen.findByRole("heading", { name: "Another saved result" })).toBeVisible();
    expect(screen.getByText("Related matches are unavailable. Showing exact matches.")).toBeVisible();
    expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ cursor: "fallback-cursor", mode: "semantic" }), expect.any(AbortSignal));
  });

  it("retains related matches and their successful first-page status on an exact continuation", async () => {
    vi.mocked(api.searchContent).mockResolvedValueOnce(response({ items: [result({ match_kind: "semantic", highlights: [] })], next_cursor: "exact-cursor", semantic_available: true }))
      .mockResolvedValueOnce(response({ items: [result({ id: "second", title: "Next exact match" })] }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "Include related matches" }));
    search();
    fireEvent.click(await screen.findByRole("button", { name: "Load more results" }));
    expect(await screen.findByRole("heading", { name: "Next exact match" })).toBeVisible();
    expect(screen.getByText("Related match")).toBeVisible();
    expect(screen.queryByText(/Related matches are unavailable/u)).not.toBeInTheDocument();
  });

  it("keeps unsafe markup and Markdown inert and handles Unicode and overlapping highlights", async () => {
    const excerpt = "🗂 local <img src=x onerror=alert(1)> [link](https://example.test)";
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [result({
      title: "<script>alert(1)</script>", excerpt,
      highlights: [{ start: 2, end: 7 }, { start: 3, end: 5 }, { start: -2, end: 4 }, { start: 5, end: 9000 }],
    })] }));
    const { container } = render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    expect(await screen.findByRole("heading", { name: "<script>alert(1)</script>" })).toBeVisible();
    expect(container.querySelectorAll("mark")).toHaveLength(1);
    expect(container.querySelector("mark")).toHaveTextContent("local");
    expect(container.querySelector(".search-excerpt")).toHaveTextContent(excerpt);
    expect(container.querySelector("img, script, a")).toBeNull();
  });

  it("applies kind, project and archive filters to the last submitted query", async () => {
    vi.mocked(api.listProjects).mockResolvedValue({ items: [{ id: "prj_private", name: "Design", private_required: true, instructions: "", created_at: "", updated_at: "" }], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 5000, max_files: 20 } });
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    await screen.findByRole("option", { name: "Design · Private" });
    search();
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledTimes(1));
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "unsubmitted change" } });
    fireEvent.click(screen.getByRole("button", { name: "Files" }));
    await waitFor(() => expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ kind: "file" }), expect.any(AbortSignal)));
    fireEvent.change(screen.getByRole("combobox", { name: "Project" }), { target: { value: "prj_private" } });
    await waitFor(() => expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ project_id: "prj_private", kind: "file" }), expect.any(AbortSignal)));
    fireEvent.change(screen.getByRole("combobox", { name: "Chat archive" }), { target: { value: "archived" } });
    await waitFor(() => expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ archived: "archived", project_id: "prj_private" }), expect.any(AbortSignal)));
    expect(screen.getByRole("button", { name: "Files" })).toHaveAttribute("aria-pressed", "true");
    const toggle = screen.getByRole("checkbox", { name: "Include related matches" });
    expect(toggle).not.toBeChecked();
    expect(vi.mocked(api.searchContent).mock.lastCall?.[1]?.mode).toBeUndefined();
    fireEvent.click(toggle);
    expect(toggle).toHaveAccessibleDescription("Related matches sample saved content in this Private Project.");
    search();
    await waitFor(() => expect(api.searchContent).toHaveBeenLastCalledWith(
      "local storage", expect.objectContaining({ kind: "file", project_id: "prj_private", archived: "archived", mode: "semantic" }), expect.any(AbortSignal),
    ));
  });

  it("cancels an earlier search and ignores its late response", async () => {
    const first = deferred<SearchResponse>();
    const second = deferred<SearchResponse>();
    vi.mocked(api.searchContent).mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search("first query");
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledTimes(1));
    const firstSignal = vi.mocked(api.searchContent).mock.calls[0][2];
    search("second query");
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledTimes(2));
    expect(firstSignal?.aborted).toBe(true);
    await act(async () => second.resolve(response({ items: [result({ title: "Current result" })] })));
    expect(await screen.findByRole("heading", { name: "Current result" })).toBeVisible();
    await act(async () => first.resolve(response({ items: [result({ title: "Stale result" })] })));
    expect(screen.queryByRole("heading", { name: "Stale result" })).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Results for “second query”" })).toBeVisible();
  });

  it("ignores a late error from a replaced query", async () => {
    const first = deferred<SearchResponse>();
    vi.mocked(api.searchContent).mockReturnValueOnce(first.promise).mockResolvedValueOnce(response({ items: [result()] }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search("first");
    search("second");
    await screen.findByRole("heading", { name: "Project decisions" });
    await act(async () => first.reject(new Error("Stale request failed")));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("cancels hidden work and reruns the saved query when visible again", async () => {
    const pending = deferred<SearchResponse>();
    vi.mocked(api.searchContent).mockReturnValueOnce(pending.promise).mockResolvedValueOnce(response({ items: [result()] }));
    const { rerender } = render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledTimes(1));
    const signal = vi.mocked(api.searchContent).mock.calls[0][2];
    rerender(<SearchWorkspace visible={false} onOpenResult={vi.fn()} />);
    expect(signal?.aborted).toBe(true);
    await act(async () => pending.resolve(response({ items: [result({ title: "Hidden result" })] })));
    expect(screen.queryByRole("heading", { name: "Hidden result" })).not.toBeInTheDocument();
    rerender(<SearchWorkspace visible onOpenResult={vi.fn()} />);
    expect(await screen.findByRole("heading", { name: "Project decisions" })).toBeVisible();
  });

  it("shows indexing separately from one specific coverage note without a duplicate partial warning", async () => {
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [result()], partial: true, indexing: true, warnings: ["A file is being processed."] }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    expect(await screen.findByText("Indexing saved content. Search again for more matches.")).toHaveAttribute("role", "status");
    expect(screen.queryByText(/These results are partial/u)).not.toBeInTheDocument();
    expect(screen.getByText("A file is being processed.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Open chat: Project decisions" })).toBeEnabled();
  });

  it("keeps multiple unique coverage details expandable and renders them as plain text", async () => {
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [result()], partial: true, warnings: [
      "1 saved file has no readable text for search.",
      "<img src=x onerror=alert(1)> could not be searched.",
      "1 saved file has no readable text for search.",
    ] }));
    const { container } = render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    const summary = await screen.findByText("Search coverage: 2 limitations");
    expect(summary).toBeVisible();
    const details = summary.closest("details");
    expect(details).not.toHaveAttribute("open");
    expect(screen.getByText("1 saved file has no readable text for search.")).not.toBeVisible();
    fireEvent.click(summary);
    expect(details).toHaveAttribute("open");
    expect(screen.getByText("1 saved file has no readable text for search.")).toBeVisible();
    expect(screen.getByText("<img src=x onerror=alert(1)> could not be searched.")).toBeVisible();
    expect(container.querySelector("img")).toBeNull();
    expect(screen.queryByText(/Some saved content is not included/u)).not.toBeInTheDocument();
  });

  it("uses one coverage fallback only when partial results have no specific explanation", async () => {
    vi.mocked(api.searchContent).mockResolvedValue(response({ partial: true }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    expect(await screen.findByText("Some saved content is not included in these results.")).toBeVisible();
    expect(screen.queryByText(/Indexing saved content/u)).not.toBeInTheDocument();
    vi.mocked(api.searchContent).mockResolvedValue(response({ partial: true, indexing: true }));
    search("another query");
    expect(await screen.findByText(/Indexing saved content/u)).toBeVisible();
    expect(screen.queryByText("Some saved content is not included in these results.")).not.toBeInTheDocument();
  });

  it("updates coverage from the latest page instead of retaining an old indexing warning", async () => {
    vi.mocked(api.searchContent).mockResolvedValueOnce(response({ items: [result()], next_cursor: "next-page", partial: true, indexing: true, warnings: ["1 saved file has no readable text for search."] }))
      .mockResolvedValueOnce(response({ items: [result({ id: "second", title: "Another saved result" })] }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    expect(await screen.findByText("Indexing saved content. Search again for more matches.")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Load more results" }));
    expect(await screen.findByRole("heading", { name: "Another saved result" })).toBeVisible();
    expect(screen.getByRole("heading", { name: "Project decisions" })).toBeVisible();
    expect(screen.queryByText(/Indexing saved content/u)).not.toBeInTheDocument();
    expect(screen.queryByText("1 saved file has no readable text for search.")).not.toBeInTheDocument();
    expect(screen.queryByText("Some saved content is not included in these results.")).not.toBeInTheDocument();
  });

  it("submits an incoming header query once and preserves the current filters", async () => {
    const onOpenResult = vi.fn();
    const { rerender } = render(<SearchWorkspace onOpenResult={onOpenResult} />);
    fireEvent.click(screen.getByRole("button", { name: "Files" }));
    fireEvent.change(screen.getByLabelText("Updated from"), { target: { value: "2026-10-01" } });
    rerender(<SearchWorkspace openRequest={{ query: "  local storage  ", serial: 1 }} onOpenResult={onOpenResult} />);
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledExactlyOnceWith("local storage", expect.objectContaining({ kind: "file", since: "2026-10-01" }), expect.any(AbortSignal)));
    expect(screen.getByRole("searchbox")).toHaveValue("local storage");
    expect(screen.getByRole("searchbox")).toHaveFocus();
    rerender(<SearchWorkspace openRequest={{ query: "local storage", serial: 1 }} onOpenResult={onOpenResult} />);
    await waitFor(() => expect(screen.getByText("No matches found. Try fewer words or broader filters.")).toBeVisible());
    expect(api.searchContent).toHaveBeenCalledTimes(1);
    rerender(<SearchWorkspace openRequest={{ query: "local storage", serial: 2 }} onOpenResult={onOpenResult} />);
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledTimes(2));
  });

  it("focuses an empty incoming header request without submitting or replacing the draft", async () => {
    const onOpenResult = vi.fn();
    const { rerender } = render(<SearchWorkspace visible={false} openRequest={{ query: "", serial: 1 }} onOpenResult={onOpenResult} />);
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "draft query" } });
    expect(screen.getByRole("searchbox")).not.toHaveFocus();
    rerender(<SearchWorkspace visible openRequest={{ query: "", serial: 1 }} onOpenResult={onOpenResult} />);
    await waitFor(() => expect(screen.getByRole("searchbox")).toHaveFocus());
    expect(screen.getByRole("searchbox")).toHaveValue("draft query");
    expect(api.searchContent).not.toHaveBeenCalled();
  });

  it("waits until visible before submitting an incoming header query", async () => {
    const onOpenResult = vi.fn();
    const { rerender } = render(<SearchWorkspace visible={false} openRequest={{ query: "local storage", serial: 1 }} onOpenResult={onOpenResult} />);
    await act(async () => {});
    expect(api.searchContent).not.toHaveBeenCalled();
    rerender(<SearchWorkspace visible openRequest={{ query: "local storage", serial: 1 }} onOpenResult={onOpenResult} />);
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledExactlyOnceWith("local storage", expect.any(Object), expect.any(AbortSignal)));
  });

  it("replaces a saved hidden query with a header query without restarting the old query", async () => {
    const onOpenResult = vi.fn();
    const { rerender } = render(<SearchWorkspace onOpenResult={onOpenResult} />);
    search("previous query");
    await screen.findByText("No matches found. Try fewer words or broader filters.");
    rerender(<SearchWorkspace visible={false} onOpenResult={onOpenResult} />);
    rerender(<SearchWorkspace visible openRequest={{ query: "next query", serial: 1 }} onOpenResult={onOpenResult} />);
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledTimes(2));
    expect(api.searchContent).toHaveBeenLastCalledWith("next query", expect.any(Object), expect.any(AbortSignal));
  });

  it("labels retained file text and opens only its stored artifact target", async () => {
    const item = result({ id: "file:fil_video:transcript:0", source_id: "fil_video", kind: "file", title: "Trees.mp4", availability: "text_only", private_required: true, target: { kind: "file", file_id: "fil_video", artifact: "transcript" } });
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [item] }));
    const open = vi.fn();
    render(<SearchWorkspace onOpenResult={open} />);
    search();
    fireEvent.click(await screen.findByRole("button", { name: "Open transcript: Trees.mp4" }));
    expect(screen.getByText("Saved text · original unavailable")).toBeVisible();
    expect(screen.getByText("Transcript")).toBeVisible();
    expect(screen.getByText("Private", { exact: true })).toBeVisible();
    expect(open).toHaveBeenCalledWith(item);
  });

  it("distinguishes a PDF page match from a generated summary for the same file", async () => {
    const title = "Sample search.pdf";
    const summary = result({ id: "summary", kind: "file", title, excerpt: "Page 3 refers to copper marigold.", target: { kind: "file", file_id: "fil_pdf", artifact: "summary" } });
    const page = result({ id: "pdf-text", kind: "file", title, excerpt: "The phrase copper marigold is here.", target: { kind: "file", file_id: "fil_pdf", artifact: "text" }, location: { kind: "pdf_page", page: 3, offset: 112 } });
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [summary, page] }));
    const open = vi.fn();
    const openPdf = vi.fn().mockResolvedValue(undefined);
    render(<SearchWorkspace onOpenResult={open} onOpenPdfMatch={openPdf} />);
    search("copper marigold");
    const summaryAction = await screen.findByRole("button", { name: `Open summary: ${title}` });
    const pageAction = screen.getByRole("button", { name: `Open PDF page 3 match: ${title}` });
    expect(summaryAction).toHaveTextContent("Open summary");
    expect(pageAction).toHaveTextContent("Open PDF page 3 match");
    fireEvent.click(summaryAction);
    fireEvent.click(pageAction);
    expect(open).toHaveBeenCalledExactlyOnceWith(summary);
    expect(openPdf).toHaveBeenCalledExactlyOnceWith(page, expect.any(AbortSignal));
    await waitFor(() => expect(pageAction).toBeEnabled());
  });

  it("keeps PDF failures on their match and cancels navigation when collapsed", async () => {
    const page = result({ kind: "file", title: "Scan.pdf", target: { kind: "file", file_id: "fil_pdf", artifact: "text" },
      location: { kind: "pdf_page", page: 3, offset: 112 } });
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [page] }));
    const pending = deferred<void>();
    const openPdf = vi.fn<(result: SearchResult, signal: AbortSignal) => Promise<void>>()
      .mockRejectedValueOnce(new api.ApiError(409, "Changed"))
      .mockReturnValueOnce(pending.promise);
    const openResult = vi.fn();
    const { rerender } = render(<SearchWorkspace onOpenResult={openResult} onOpenPdfMatch={openPdf} />);
    search();
    const match = await screen.findByRole("button", { name: "Open PDF page 3 match: Scan.pdf" });
    fireEvent.click(match);
    expect(await screen.findByRole("alert")).toHaveTextContent("This PDF changed after the search.");
    expect(match).toBeEnabled();

    fireEvent.click(match);
    expect(screen.getByRole("button", { name: "Opening PDF: Scan.pdf" })).toBeDisabled();
    rerender(<SearchWorkspace visible={false} onOpenResult={openResult} onOpenPdfMatch={openPdf} />);
    expect(openPdf.mock.calls[1][1].aborted).toBe(true);
    await act(async () => pending.reject(new Error("Late failure")));
    rerender(<SearchWorkspace onOpenResult={openResult} onOpenPdfMatch={openPdf} />);
    await waitFor(() => expect(match).toBeEnabled());
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(openResult).not.toHaveBeenCalled();
  });

  it("labels generated summaries, visual notes, and saved agent reports", async () => {
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [
      result({ id: "summary", kind: "file", title: "Overview", target: { kind: "file", file_id: "fil_one", artifact: "summary" } }),
      result({ id: "agent", kind: "agent", title: "Crusades timeline", target: { kind: "agent", task_id: "agt_first", step_id: "research" } }),
      result({ id: "visual", kind: "file", title: "Scanned diagram", target: { kind: "file", file_id: "fil_visual", artifact: "visual" } }),
    ] }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    expect(await screen.findByText("Generated summary")).toBeVisible();
    expect(screen.getByText("Saved research")).toBeVisible();
    expect(screen.getByText("Generated report")).toBeVisible();
    expect(screen.getByText("Generated visual notes")).toBeVisible();
  });

  it("applies inclusive activity date filters and resets pagination for the saved query", async () => {
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: [result()], next_cursor: "next-page" }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    fireEvent.click(await screen.findByRole("button", { name: "Load more results" }));
    await waitFor(() => expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ cursor: "next-page" }), expect.any(AbortSignal)));
    fireEvent.change(screen.getByLabelText("Updated from"), { target: { value: "2026-10-01" } });
    await waitFor(() => expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ since: "2026-10-01", cursor: undefined }), expect.any(AbortSignal)));
    fireEvent.change(screen.getByLabelText("Updated through"), { target: { value: "2026-10-29" } });
    await waitFor(() => expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ since: "2026-10-01", until: "2026-10-29", cursor: undefined }), expect.any(AbortSignal)));
    expect(screen.getByText("Activity dates use UTC. Both dates are included.")).toBeVisible();
    fireEvent.change(screen.getByLabelText("Updated from"), { target: { value: "" } });
    await waitFor(() => expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ since: undefined, until: "2026-10-29" }), expect.any(AbortSignal)));
  });

  it("blocks a reversed date range and uses the corrected dates when searching", async () => {
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("Updated from"), { target: { value: "2026-10-29" } });
    fireEvent.change(screen.getByLabelText("Updated through"), { target: { value: "2026-10-01" } });
    expect(screen.getByRole("alert")).toHaveTextContent("The start date must be on or before the end date.");
    search();
    expect(api.searchContent).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText("Updated through"), { target: { value: "2026-10-30" } });
    search();
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledExactlyOnceWith("local storage", expect.objectContaining({ since: "2026-10-29", until: "2026-10-30" }), expect.any(AbortSignal)));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("retries the failed request without losing the submitted query and filters", async () => {
    vi.mocked(api.searchContent).mockRejectedValueOnce(new api.ApiError(503, "Search is temporarily unavailable.")).mockResolvedValueOnce(response({ items: [result()] }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Agents" }));
    search();
    expect(await screen.findByRole("alert")).toHaveTextContent("Search is temporarily unavailable.");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { name: "Project decisions" })).toBeVisible();
    expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ kind: "agent" }), expect.any(AbortSignal));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("paginates with the saved query, deduplicates matches and retries a failed next page", async () => {
    vi.mocked(api.searchContent).mockResolvedValueOnce(response({ items: [result()], next_cursor: "next-page" }))
      .mockRejectedValueOnce(new Error("Connection lost"))
      .mockResolvedValueOnce(response({ items: [result(), result({ id: "second", title: "Another saved result" })] }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    fireEvent.click(await screen.findByRole("button", { name: "Load more results" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Connection lost");
    expect(screen.getByRole("heading", { name: "Project decisions" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { name: "Another saved result" })).toBeVisible();
    expect(screen.getAllByRole("heading", { name: "Project decisions" })).toHaveLength(1);
    expect(api.searchContent).toHaveBeenLastCalledWith("local storage", expect.objectContaining({ cursor: "next-page" }), expect.any(AbortSignal));
    expect(screen.queryByRole("button", { name: "Load more results" })).not.toBeInTheDocument();
  });

  it("bounds visible results and explains how to narrow a large result set", async () => {
    vi.mocked(api.searchContent).mockResolvedValue(response({ items: Array.from({ length: 205 }, (_, index) => result({ id: `result_${index}` })), next_cursor: "more" }));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    expect(await screen.findByText(/Showing the first 200 matches/u)).toBeVisible();
    expect(screen.getAllByRole("article")).toHaveLength(200);
    expect(screen.queryByRole("button", { name: "Load more results" })).not.toBeInTheDocument();
  });

  it("keeps search usable if Project filters cannot load", async () => {
    vi.mocked(api.listProjects).mockRejectedValue(new Error("Projects offline"));
    render(<SearchWorkspace onOpenResult={vi.fn()} />);
    expect(await screen.findByText(/Project filters are unavailable/u)).toBeVisible();
    search();
    expect(await screen.findByText("No matches found. Try fewer words or broader filters.")).toBeVisible();
  });

  it("aborts the pending request on unmount", async () => {
    vi.mocked(api.searchContent).mockReturnValue(new Promise(() => {}));
    const { unmount } = render(<SearchWorkspace onOpenResult={vi.fn()} />);
    search();
    await waitFor(() => expect(api.searchContent).toHaveBeenCalledTimes(1));
    const signal = vi.mocked(api.searchContent).mock.calls[0][2];
    unmount();
    expect(signal?.aborted).toBe(true);
  });
});
