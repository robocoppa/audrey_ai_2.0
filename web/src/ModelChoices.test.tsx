import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import type { AudreyModel, ModelCategory } from "./api";
import { ModelChoices } from "./ModelChoices";

const workflow: AudreyModel = {
  id: "fast", label: "Fast", kind: "workflow", mode: "fast", presentation: "fast",
  description: "Quick everyday answers.", capabilities: ["text", "tools"], enabled: true,
  visibility: "public", audience: "users", roles: ["users"], portrait_url: "",
};

function setup(item: AudreyModel, ...others: AudreyModel[]) {
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(50, 60, 400, 40));
  const onChoose = vi.fn();
  const props = { groups: [{ label: "Audrey models", items: [item, ...others] }], selectedId: workflow.id, onChoose };
  render(<ModelChoices {...props} />);
  return { onChoose, option: screen.getByRole("button", { name: "Fast" }),
    info: screen.getByRole("button", { name: "Scores for Fast" }) };
}

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

it("waits for a deliberate hover on each model, even after viewing another model", () => {
  vi.useFakeTimers();
  const { option } = setup({ ...workflow, blurb: "Quick answers" },
    { ...workflow, id: "deep", label: "Deep", blurb: "Detailed answers" });
  const deep = screen.getByRole("button", { name: "Deep" });
  const mouse = { pointerType: "mouse" };
  fireEvent.pointerEnter(option, mouse);
  act(() => vi.advanceTimersByTime(599));
  expect(screen.queryByRole("tooltip")).toBeNull();
  act(() => vi.advanceTimersByTime(1));
  expect(screen.getByRole("tooltip")).toHaveTextContent("Quick answers");

  fireEvent.pointerLeave(option, mouse);
  fireEvent.pointerEnter(deep, mouse);
  expect(screen.queryByRole("tooltip")).toBeNull();
  act(() => vi.advanceTimersByTime(599));
  expect(screen.queryByRole("tooltip")).toBeNull();
  act(() => vi.advanceTimersByTime(1));
  expect(screen.getByRole("tooltip")).toHaveTextContent("Detailed answers");
});

it("cancels a passing hover on exit or scroll and opens immediately on an info click", () => {
  vi.useFakeTimers();
  const { option, info } = setup(workflow);
  const mouse = { pointerType: "mouse" };
  fireEvent.pointerEnter(option, mouse);
  act(() => vi.advanceTimersByTime(400));
  fireEvent.pointerLeave(option, mouse);
  act(() => vi.advanceTimersByTime(700));
  expect(screen.queryByRole("tooltip")).toBeNull();

  fireEvent.pointerEnter(option, mouse);
  fireEvent.scroll(option.closest(".model-picker-options")!, { target: { scrollTop: 20 } });
  act(() => vi.advanceTimersByTime(700));
  expect(screen.queryByRole("tooltip")).toBeNull();
  fireEvent.click(info);
  expect(screen.getByRole("tooltip")).toBeVisible();
});

it("opens immediately on info hover and cancels the pending row preview", () => {
  vi.useFakeTimers();
  const { option, info, onChoose } = setup(workflow);
  fireEvent.pointerEnter(option, { pointerType: "mouse" });
  expect(screen.queryByRole("tooltip")).toBeNull();
  fireEvent.pointerEnter(info, { pointerType: "mouse" });
  expect(screen.getByRole("tooltip")).toBeVisible();
  expect(info).toHaveAttribute("aria-expanded", "true");
  fireEvent.keyDown(info, { key: "Escape" });
  act(() => vi.advanceTimersByTime(700));
  expect(screen.queryByRole("tooltip")).toBeNull();
  expect(onChoose).not.toHaveBeenCalled();
});

it("leaves info taps in control on touch screens", () => {
  const { info } = setup(workflow);
  fireEvent.pointerEnter(info, { pointerType: "touch" });
  expect(screen.queryByRole("tooltip")).toBeNull();
  fireEvent.click(info, { detail: 1 });
  expect(screen.getByRole("tooltip")).toBeVisible();
  fireEvent.click(info, { detail: 1 });
  expect(screen.queryByRole("tooltip")).toBeNull();
});

it.each([
  ["paired", "Main scores use two tasks"],
  ["other", "Main scores use different tests"],
] as const)("explains %s benchmarks beside the name and without requiring a hover", (benchmark, note) => {
  const score = { score: 8, samples: 2, as_of: "2026-12-06" };
  const { option, info, onChoose } = setup({
    ...workflow,
    scorecard: {
      location: "adaptive",
      primary_benchmark: benchmark,
      scores: { reasoning: score, writing: score, coding: score },
    },
  });
  expect(option.querySelector("strong")).toHaveTextContent("Fast*");
  expect(option).toHaveAccessibleName("Fast");
  expect(option).toHaveAccessibleDescription(expect.stringContaining(note));
  expect(screen.queryByRole("tooltip")).toBeNull();
  fireEvent.click(info);
  const tooltip = screen.getByRole("tooltip");
  expect(tooltip).toHaveTextContent("* " + note);
  expect(within(tooltip).getAllByRole("definition")).toHaveLength(3);
  fireEvent.click(option);
  expect(onChoose).toHaveBeenCalledWith("fast");
});

it("keeps three scores in the row and lists all measured categories in the tooltip", () => {
  const categories: ModelCategory[] = ["reasoning", "writing", "coding", "mathematics", "knowledge",
    "research", "instructions", "agentic", "vision", "context"];
  const { option, info, onChoose } = setup({
    ...workflow,
    blurb: "Multi-model analysis",
    strengths: "Lengthy benchmark background",
    scorecard: {
      location: "mixed",
      primary_benchmark: "standard",
      scores: Object.fromEntries(categories.map((key, index) => [
        key, { score: index, samples: index + 5, as_of: "2026-12-06" },
      ])),
      speed: { first_text_seconds: 1.25, total_seconds: 2.5, tokens_per_second: null, as_of: "2026-12-06" },
    },
  });
  expect(option).toHaveTextContent("Reasoning0.0Writing1.0Coding2.0");
  expect(option).not.toHaveTextContent("*");
  expect(screen.queryByText("Mathematics")).toBeNull();
  fireEvent.click(info);
  const tip = screen.getByRole("tooltip");
  const card = within(tip);
  expect(tip).toHaveTextContent("Local + cloud · Multi-model analysis");
  expect(card.getAllByRole("term").map((item) => item.textContent)).toEqual([
    "Reasoning", "Writing", "Coding", "Mathematics", "Knowledge", "Research", "Instructions", "Tool use", "Vision", "Context",
  ]);
  expect(card.getAllByRole("definition").map((item) => item.textContent)).toEqual([
    "0.0", "1.0", "2.0", "3.0", "4.0", "5.0", "6.0", "7.0", "8.0", "9.0",
  ]);
  expect(tip).not.toHaveTextContent(/\*|2026|Tested|Samples|First update|1\.25|Lengthy benchmark|Tasks vary/u);
  expect(onChoose).not.toHaveBeenCalled();
  fireEvent.keyDown(info, { key: "Escape" });
  expect(screen.queryByRole("tooltip")).toBeNull();
  fireEvent.click(option);
  expect(onChoose).toHaveBeenCalledWith("fast");
});

it("keeps zero scores and skips missing categories without repeating the location", () => {
  const { info, option } = setup({
    ...workflow,
    blurb: "Private local processing",
    scorecard: { location: "local", scores: { vision: { score: 0, samples: 1, as_of: "2026-12-06" } } },
  });
  expect(option).not.toHaveTextContent("*");
  fireEvent.click(info);
  expect(screen.getByRole("tooltip")).toHaveTextContent(/^Private local processingVision0\.0$/u);
});

it("shows a short hint without an empty list for older catalogs", () => {
  const { option, info, onChoose } = setup({ ...workflow, blurb: "Older catalog blurb" });
  expect(option).not.toHaveTextContent("Older catalog blurb");
  expect(option).toHaveTextContent("Reasoning—Writing—Coding—");
  fireEvent.click(info);
  expect(screen.getByRole("tooltip")).toHaveTextContent(/^Older catalog blurb$/u);
  expect(screen.queryByRole("term")).toBeNull();
  fireEvent.click(info);
  expect(screen.queryByRole("tooltip")).toBeNull();
  fireEvent.click(option);
  expect(onChoose).toHaveBeenCalledWith("fast");
});
