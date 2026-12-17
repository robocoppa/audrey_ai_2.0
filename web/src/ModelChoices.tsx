import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";

import type { AudreyModel, ModelCategory } from "./api";
import autoPortrait from "./assets/models/audrey2.png";
import deepPortrait from "./assets/models/audrey7.png";
import fastPortrait from "./assets/models/audrey3.png";
import researchPortrait from "./assets/models/audrey8.png";
import videoPortrait from "./assets/models/audrey9.png";
import cloudPortrait from "./assets/models/cloudModel.png";
import localPortrait from "./assets/models/localModel.png";
import privatePortrait from "./assets/models/audrey5.png";
import "./ModelChoices.css";

const MODEL_PORTRAITS: Readonly<Record<string, string>> = {
  auto: autoPortrait,
  fast: fastPortrait,
  deep: deepPortrait,
  research: researchPortrait,
  video: videoPortrait,
  cloud: cloudPortrait,
  local: localPortrait,
};

const MODEL_CAPABILITY_LABELS: Readonly<Record<string, string>> = {
  text: "Text",
  files: "Files",
  tools: "Tools",
  thinking: "Reasoning",
  web: "Web search",
  video: "Video",
  private: "Private processing",
};

export function ModelPortrait({ model, thumbnail = false }: { model: AudreyModel; thumbnail?: boolean }) {
  const fallback = model.id === "private" ? privatePortrait : MODEL_PORTRAITS[model.presentation] || autoPortrait;
  const custom = model.id !== "private" && model.portrait_url;
  return (
    <img
      src={custom || fallback}
      alt=""
      aria-hidden="true"
      loading={thumbnail ? "lazy" : "eager"}
      decoding="async"
      onError={({ currentTarget }) => {
        if (currentTarget.getAttribute("src") !== fallback) currentTarget.src = fallback;
      }}
    />
  );
}

const PRIMARY = ["reasoning", "writing", "coding"] as const;
const CATEGORIES: Record<ModelCategory, string> = {
  reasoning: "Reasoning", writing: "Writing", coding: "Coding", mathematics: "Mathematics",
  knowledge: "Knowledge", research: "Research", instructions: "Instructions", agentic: "Agentic",
  vision: "Vision", context: "Context",
};
const LOCATIONS: Record<string, string> = { local: "Local", cloud: "Cloud", mixed: "Local + cloud", adaptive: "Adaptive" };
const dateFormat = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });

function testedDate(date: string) {
  return dateFormat.format(new Date(date));
}

function modelName(model: AudreyModel) {
  return model.kind === "direct" ? model.id.slice("direct/".length) : model.label;
}

function formatScore(model: AudreyModel, category: ModelCategory) {
  return model.scorecard?.scores[category]?.score.toFixed(1) ?? "—";
}

function capabilities(model: AudreyModel) {
  const location = model.scorecard?.location ?? model.presentation;
  const supported = model.capabilities
    .filter((key) => model.kind !== "direct" || key === "text" || key === "thinking")
    .map((key) => MODEL_CAPABILITY_LABELS[key]);
  return [LOCATIONS[location], ...supported].filter(Boolean).join(" · ");
}

function describeChoice(model: AudreyModel) {
  const scores = PRIMARY.map((key) => {
    const value = formatScore(model, key);
    return `${CATEGORIES[key]} ${value === "—" ? "unrated" : `${value} out of 10`}`;
  });
  return [scores.join(", ") + ".", model.strengths?.trim() || model.description, capabilities(model)].join(" ");
}

function ModelRatings({ model }: { model: AudreyModel }) {
  const { scores, speed } = model.scorecard ?? {};
  const keys = Object.keys(CATEGORIES) as ModelCategory[];
  const measured = keys.flatMap((key) => {
    const rating = scores?.[key];
    return rating ? [{ key, ...rating }] : [];
  });
  const missing = keys.filter((key) => !scores?.[key]).map((key) => CATEGORIES[key]);
  return <>
    <strong>{modelName(model)}</strong>
    <div className="model-score-capabilities">{capabilities(model)}</div>
    <p>{model.strengths?.trim() || model.description}</p>
    {measured.length > 0 && (
      <table>
        <thead><tr><th>Category</th><th>/ 10</th><th>Samples</th><th>Tested</th></tr></thead>
        <tbody>
          {measured.map(({ key, samples, as_of }) => <tr key={key}>
            <th scope="row">{CATEGORIES[key]}</th>
            <td>{formatScore(model, key)}</td>
            <td>{samples}</td>
            <td>{testedDate(as_of)}</td>
          </tr>)}
        </tbody>
      </table>
    )}
    {measured.length > 0 && <p className="model-score-note">
      Tasks vary by model. Some prompts were repeated.
      {model.kind === "workflow" && " These scores cover text prompts."}
      {scores?.agentic && " Agentic measures tool use."}
      {scores?.context && " Context measures recall from a long input."}
    </p>}
    {missing.length > 0 && <p className="model-score-note">— Unrated · {measured.length
      ? missing.join(", ") : "No category scores yet"}</p>}
    {speed && <div className="model-score-speed">
      <div>Median speed · {testedDate(speed.as_of)}</div>
      <span>{model.kind === "workflow" ? "First update" : "First text"} {speed.first_text_seconds.toFixed(2)}s</span>
      <span>Total {speed.total_seconds.toFixed(2)}s</span>
      {speed.tokens_per_second != null && <span>{speed.tokens_per_second.toFixed(1)} tok/s</span>}
    </div>}
  </>;
}

// Prefer the side of the picker. On phones, leave the selected row and
// its info button exposed and let the tooltip scroll within the larger gap.
function ScoreTooltip({ id, anchor, model, onEnter, onLeave }: {
  id: string;
  anchor: HTMLElement;
  model: AudreyModel;
  onEnter: () => void;
  onLeave: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const tip = ref.current;
    const scroller = anchor.closest(".model-picker-options");
    if (!tip || !scroller) return;
    const panel = scroller.closest(".model-picker") ?? scroller;
    const viewport = window.visualViewport;
    const place = () => {
      const row = anchor.getBoundingClientRect();
      const box = panel.getBoundingClientRect();
      const left = (viewport?.offsetLeft ?? 0) + 8;
      const top = (viewport?.offsetTop ?? 0) + 8;
      const right = left + (viewport?.width ?? window.innerWidth) - 16;
      const bottom = top + (viewport?.height ?? window.innerHeight) - 16;
      const width = Math.min(316, right - left);
      const fitsRight = right - box.right >= width + 4;
      const beside = fitsRight || box.left - left >= width + 4;
      const above = row.top - top > bottom - row.bottom;
      const maxHeight = beside ? bottom - top : (above ? row.top - top : bottom - row.bottom) - 4;
      const x = beside ? (fitsRight ? box.right + 4 : box.left - width - 4)
        : Math.max(left, Math.min(row.right - width, right - width));
      Object.assign(tip.style, {
        width: `${width}px`, maxHeight: `${maxHeight}px`, left: `${x}px`,
      });
      const height = tip.offsetHeight;
      const y = beside ? Math.max(top, Math.min(row.top - height / 2, bottom - height))
        : above ? row.top - height - 4 : row.bottom + 4;
      tip.style.top = `${y}px`;
    };
    place();
    const observer = new ResizeObserver(place);
    observer.observe(anchor);
    observer.observe(tip);
    window.addEventListener("resize", place);
    scroller.addEventListener("scroll", place);
    viewport?.addEventListener("resize", place);
    viewport?.addEventListener("scroll", place);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", place);
      scroller.removeEventListener("scroll", place);
      viewport?.removeEventListener("resize", place);
      viewport?.removeEventListener("scroll", place);
    };
  }, [anchor]);
  return <div
    ref={ref}
    id={id}
    role="tooltip"
    className="model-score-tooltip"
    onPointerEnter={onEnter}
    onPointerLeave={(event) => { if (event.pointerType !== "touch") onLeave(); }}
    onPointerDown={(event) => event.preventDefault()}
  ><ModelRatings model={model} /></div>;
}

type Preview = { modelId: string; anchor: HTMLElement; pinned?: boolean };

export function ModelChoices({ groups, selectedId, onChoose }: {
  groups: { label: string; items: AudreyModel[] }[];
  selectedId: string;
  onChoose: (modelId: string) => void;
}) {
  const tooltipId = useId();
  const [preview, setPreview] = useState<Preview | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const cancel = () => window.clearTimeout(timer.current);
  useEffect(() => cancel, []);

  function show(next: Preview | null, delay = 0) {
    cancel();
    if (delay) timer.current = window.setTimeout(() => setPreview(next), delay);
    else setPreview(next);
  }

  const current = preview && groups.flatMap((group) => group.items).find((item) => item.id === preview.modelId);
  return <div
    className="model-picker-options"
    onScroll={(event) => {
      if (!preview) return;
      const row = preview.anchor.getBoundingClientRect();
      const list = event.currentTarget.getBoundingClientRect();
      if (row.bottom <= list.top || row.top >= list.bottom) show(null);
    }}
    onKeyDown={(event) => {
      if (event.key === "Escape" && preview) {
        event.preventDefault();
        event.stopPropagation();
        show(null);
      }
    }}
  >
    {groups.map(({ label, items }) => (
      <div key={label} className="model-choice-group" role="group" aria-label={label}>
        <div className="model-choice-heading" aria-hidden="true">
          <strong>{label}</strong>
          {PRIMARY.map((key) => <span key={key}>{CATEGORIES[key]}</span>)}
        </div>
        <div className="composer-choice-options">
          {items.map((item) => {
            const name = modelName(item);
            const expanded = preview?.modelId === item.id;
            return <div key={item.id} className="model-choice"
              onPointerEnter={(event) => {
                if (event.pointerType === "mouse" && !preview?.pinned) {
                  show({ modelId: item.id, anchor: event.currentTarget }, preview ? 0 : 300);
                }
              }}
              onPointerLeave={(event) => {
                if (event.pointerType === "mouse" && !preview?.pinned) show(null, 120);
              }}
              onBlur={() => show(null)}
            >
              <button
                type="button"
                aria-label={name}
                aria-description={describeChoice(item)}
                aria-pressed={item.id === selectedId}
                onClick={() => onChoose(item.id)}
              >
                <ModelPortrait model={item} thumbnail />
                <strong>{name}</strong>
                {PRIMARY.map((key) => <span className="model-choice-score" key={key}>
                  <span>{CATEGORIES[key]}</span>
                  <b>{formatScore(item, key)}</b>
                </span>)}
              </button>
              <button
                className="model-score-info"
                type="button"
                aria-label={`Scores for ${name}`}
                aria-describedby={expanded ? tooltipId : undefined}
                aria-expanded={expanded}
                onFocus={(event) => {
                  if (event.currentTarget.matches(":focus-visible")) {
                    show({ modelId: item.id, anchor: event.currentTarget.parentElement! });
                  }
                }}
                onClick={(event) => show(expanded && (preview.pinned || !event.detail) ? null : {
                  modelId: item.id, anchor: event.currentTarget.parentElement!, pinned: true,
                })}
              >
                <svg viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <circle cx="10" cy="10" r="8" />
                  <path d="M10 9.5v4.4M10 6v.4" strokeLinecap="round" />
                </svg>
              </button>
            </div>;
          })}
        </div>
      </div>
    ))}
    {preview && current && <ScoreTooltip key={current.id} id={tooltipId} anchor={preview.anchor} model={current}
      onEnter={cancel} onLeave={() => { if (!preview.pinned) show(null, 120); }} />}
  </div>;
}
