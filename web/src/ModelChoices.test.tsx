import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import type { AudreyModel, ModelCategory } from "./api";
import { ModelChoices } from "./ModelChoices";

const workflow: AudreyModel = {
  id: "fast", label: "Fast", kind: "workflow", mode: "fast", presentation: "fast",
  description: "Quick everyday answers.", capabilities: ["text", "tools"], enabled: true,
  visibility: "public", audience: "users", roles: ["users"], portrait_url: "",
};

function setup(item: AudreyModel) {
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(50, 60, 400, 40));
  const onChoose = vi.fn();
  const props = { groups: [{ label: "Audrey models", items: [item] }], selectedId: workflow.id, onChoose };
  render(<ModelChoices {...props} />);
  return { onChoose, option: screen.getByRole("button", { name: "Fast" }),
    info: screen.getByRole("button", { name: "Scores for Fast" }) };
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it("shows only three primary scores until the user requests a full scorecard", () => {
  const categories: ModelCategory[] = ["reasoning", "writing", "coding", "mathematics", "knowledge",
    "research", "instructions", "agentic", "vision", "context"];
  const { option, info, onChoose } = setup({
    ...workflow,
    scorecard: {
      location: "mixed",
      scores: Object.fromEntries(categories.map((key, index) => [
        key, { score: index, samples: index + 5, as_of: "2026-12-06" },
      ])),
      speed: { first_text_seconds: 1.25, total_seconds: 2.5, tokens_per_second: null, as_of: "2026-12-06" },
    },
  });
  expect(option).toHaveTextContent("Reasoning0.0Writing1.0Coding2.0");
  expect(screen.queryByText("Mathematics")).toBeNull();
  fireEvent.click(info);
  const card = within(screen.getByRole("tooltip"));
  expect(card.getByText(/Local \+ cloud/u)).toBeVisible();
  expect(card.getAllByRole("rowheader")).toHaveLength(10);
  expect(card.getByRole("row", { name: /Instructions 6.0 11 Dec 6, 2026/u })).toBeVisible();
  expect(card.getByText(/Tasks vary by model. Some prompts were repeated/u)).toBeVisible();
  expect(card.getByText(/Agentic measures tool use/u)).toBeVisible();
  expect(card.getByText("First update 1.25s")).toBeVisible();
  expect(card.queryByText(/tok\/s/u)).toBeNull();
  expect(onChoose).not.toHaveBeenCalled();
  fireEvent.keyDown(info, { key: "Escape" });
  expect(screen.queryByRole("tooltip")).toBeNull();
  fireEvent.click(option);
  expect(onChoose).toHaveBeenCalledWith("fast");
});

it("distinguishes a missing score from a measured zero and keeps an older catalog usable", () => {
  const { option, info, onChoose } = setup({ ...workflow, blurb: "Older catalog blurb" });
  expect(option).not.toHaveTextContent("Older catalog blurb");
  expect(option).toHaveTextContent("Reasoning—Writing—Coding—");
  fireEvent.click(info);
  expect(screen.getByRole("tooltip")).toHaveTextContent("Unrated");
  expect(screen.queryByRole("table")).toBeNull();
  fireEvent.click(info);
  expect(screen.queryByRole("tooltip")).toBeNull();
  fireEvent.click(option);
  expect(onChoose).toHaveBeenCalledWith("fast");
});
