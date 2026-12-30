import { forwardRef, useId, type FormEvent } from "react";
import { Search } from "lucide-react";
import type { Depth } from "../lib/api";
import { getDepthOptions, type DepthBudgetStatus } from "../lib/labels";
import type { ResearchOptions } from "../lib/research-options";
import { Button, Kbd, Segmented } from "./ui";

export type { ResearchOptions };

interface ResearchFormProps {
  topic: string;
  onTopicChange: (topic: string) => void;
  options: ResearchOptions;
  onOptionsChange: (options: ResearchOptions) => void;
  onSubmit: () => void;
  busy?: boolean;
  /** Effective per-depth source budgets reported by `/api/health`. */
  depthBudgets?: Partial<Record<Depth, number>> | null;
  /** Whether `/api/health` depth budgets are still loading, ready, or unavailable. */
  depthBudgetStatus?: DepthBudgetStatus;
  /** When set, the form is disabled and this explains why. */
  disabledReason?: string | null;
  variant: "hero" | "compact";
}

export const MAX_TOPIC_LENGTH = 500;

export const ResearchForm = forwardRef<HTMLInputElement, ResearchFormProps>(function ResearchForm(
  {
    topic,
    onTopicChange,
    options,
    onOptionsChange,
    onSubmit,
    busy,
    depthBudgets,
    depthBudgetStatus,
    disabledReason,
    variant,
  },
  inputRef
) {
  const id = useId();
  const depthOptions = getDepthOptions(depthBudgets, depthBudgetStatus);
  const tooShort = topic.trim().length > 0 && topic.trim().length < 3;
  const disabled = Boolean(disabledReason) || busy;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (disabled || topic.trim().length < 3) return;
    onSubmit();
  };

  if (variant === "compact") {
    return (
      <form onSubmit={submit} className="space-y-2" noValidate role="search">
        <div className="flex flex-wrap items-center gap-2">
          <div
            className="w-full sm:w-auto sm:flex-1 min-w-0 sm:min-w-[220px] rounded-xl border p-1 flex items-center gap-2"
            style={{ background: "var(--surface)", borderColor: "var(--border-strong)" }}
          >
            <Search size={16} className="ml-2 shrink-0" style={{ color: "var(--text-subtle)" }} aria-hidden="true" />
            <label htmlFor={`${id}-topic`} className="sr-only">
              Research question
            </label>
            <input
              ref={inputRef}
              id={`${id}-topic`}
              type="text"
              value={topic}
              maxLength={MAX_TOPIC_LENGTH}
              onChange={(e) => onTopicChange(e.target.value)}
              placeholder="Ask another question…"
              aria-invalid={tooShort || undefined}
              className="flex-1 min-w-0 min-h-[40px] px-1 bg-transparent text-sm outline-none"
              style={{ color: "var(--text)" }}
              enterKeyHint="search"
            />
            <Button type="submit" variant="primary" size="sm" disabled={disabled || topic.trim().length < 3} loading={busy}>
              Research
            </Button>
          </div>
          <label htmlFor={`${id}-depth`} className="sr-only">
            Detail level
          </label>
          <select
            id={`${id}-depth`}
            value={options.depth}
            disabled={busy}
            onChange={(e) => onOptionsChange({ ...options, depth: e.target.value as Depth })}
            className="w-full sm:w-auto max-w-full min-h-[44px] px-3 rounded-lg border text-sm"
            style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
          >
            {depthOptions.map((d) => (
              <option key={d.id} value={d.id}>
                {d.label} ({d.hint})
              </option>
            ))}
          </select>
        </div>

        <div
          className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs px-0.5"
          role="group"
          aria-label="Research options"
          style={{ color: "var(--text-muted)" }}
        >
          <label className="min-h-[36px] inline-flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={options.enableSkeptic}
              disabled={busy}
              onChange={(e) => onOptionsChange({ ...options, enableSkeptic: e.target.checked })}
              className="w-4 h-4 shrink-0"
              style={{ accentColor: "var(--accent)" }}
            />
            <span style={{ color: "var(--text)" }}>Search for opposing evidence</span>
            <span
              className="font-semibold"
              style={{ color: options.enableSkeptic ? "var(--text-subtle)" : "var(--caution-text)" }}
            >
              · {options.enableSkeptic ? "On" : "Off"}
            </span>
          </label>
          <label className="min-h-[36px] inline-flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={options.useCache}
              disabled={busy}
              onChange={(e) => onOptionsChange({ ...options, useCache: e.target.checked })}
              className="w-4 h-4 shrink-0"
              style={{ accentColor: "var(--accent)" }}
            />
            <span style={{ color: "var(--text)" }}>Reuse recent results</span>
            <span
              className="font-semibold"
              style={{ color: options.useCache ? "var(--text-subtle)" : "var(--caution-text)" }}
            >
              · {options.useCache ? "On" : "Fresh"}
            </span>
          </label>
        </div>
        {(disabledReason || tooShort) && (
          <p className="text-xs px-0.5" style={{ color: "var(--caution-text)" }}>
            {disabledReason || "Questions need at least 3 characters."}
          </p>
        )}
      </form>
    );
  }

  return (
    <form onSubmit={submit} className="space-y-4" noValidate role="search">
      <div
        className="rounded-2xl border p-2 flex flex-col sm:flex-row sm:items-center gap-2 surface-morph focus-within:shadow-[var(--shadow-hover)]"
        style={{ background: "var(--surface)", borderColor: "var(--border-strong)" }}
      >
        <label htmlFor={`${id}-topic`} className="sr-only">
          Research question
        </label>
        <input
          ref={inputRef}
          id={`${id}-topic`}
          type="text"
          value={topic}
          maxLength={MAX_TOPIC_LENGTH}
          autoFocus
          onChange={(e) => onTopicChange(e.target.value)}
          placeholder="Ask a question, e.g. Are solid-state EV batteries ready?"
          aria-describedby={`${id}-hint`}
          aria-invalid={tooShort || undefined}
          className="flex-1 min-w-0 min-h-[48px] px-3 bg-transparent text-base outline-none"
          style={{ color: "var(--text)" }}
          enterKeyHint="search"
        />
        <Button
          type="submit"
          variant="primary"
          className="w-full sm:w-auto min-h-[48px] px-6 text-[15px]"
          disabled={disabled || topic.trim().length < 3}
          loading={busy}
        >
          Research
        </Button>
      </div>
      <p id={`${id}-hint`} className="text-xs flex flex-wrap items-center gap-x-3 gap-y-1 px-1" style={{ color: tooShort ? "var(--caution-text)" : "var(--text-subtle)" }}>
        {disabledReason ? (
          <span>{disabledReason}</span>
        ) : tooShort ? (
          <span>Questions need at least 3 characters.</span>
        ) : (
          <>
            <span>Specific questions give better reports.</span>
            <span className="hidden sm:inline-flex items-center gap-1">
              Press <Kbd>/</Kbd> anywhere to jump here.
            </span>
          </>
        )}
        {topic.length > MAX_TOPIC_LENGTH - 60 && (
          <span className="ml-auto tabular-nums">
            {topic.length}/{MAX_TOPIC_LENGTH}
          </span>
        )}
      </p>

      <div className="space-y-3">
        <Segmented
          name={`${id}-depth`}
          label="How thorough should the research be?"
          value={options.depth}
          onChange={(depth) => onOptionsChange({ ...options, depth })}
          options={depthOptions.map((d) => ({ id: d.id, label: d.label, hint: d.hint }))}
        />
        <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm px-1" style={{ color: "var(--text-muted)" }}>
          <label className="min-h-[36px] inline-flex items-start gap-2">
            <input
              type="checkbox"
              checked={options.enableSkeptic}
              onChange={(e) => onOptionsChange({ ...options, enableSkeptic: e.target.checked })}
              className="w-4 h-4 mt-1"
              style={{ accentColor: "var(--accent)" }}
            />
            <span>
              <span className="block" style={{ color: "var(--text)" }}>Search for opposing evidence</span>
              <span className="block text-xs">Actively looks for sources that disagree.</span>
            </span>
          </label>
          <label className="min-h-[36px] inline-flex items-start gap-2">
            <input
              type="checkbox"
              checked={options.useCache}
              onChange={(e) => onOptionsChange({ ...options, useCache: e.target.checked })}
              className="w-4 h-4 mt-1"
              style={{ accentColor: "var(--accent)" }}
            />
            <span>
              <span className="block" style={{ color: "var(--text)" }}>Reuse recent results</span>
              <span className="block text-xs">Faster and saves free API quota. Turn off for fresh pages.</span>
            </span>
          </label>
        </div>
      </div>
    </form>
  );
});
