import { useEffect, useState } from "react";
import { CheckCircle2, Circle, CircleSlash, Loader2, PencilLine, RotateCcw, Square, TriangleAlert, WifiOff } from "lucide-react";
import { CONFLICT_LABELS, STAGE_LABELS, STAGE_ORDER, formatDuration } from "../lib/labels";
import { EMPTY_PROGRESS_COUNTERS, type LiveConflict } from "../lib/live-progress";
import type { ProgressCounters, ResearchStep } from "../types";
import { Badge, Button, Card } from "./ui";

export type LivePhase = "running" | "cancelling" | "completed" | "failed" | "cancelled" | "lost";
export type { LiveConflict };

interface RunProgressProps {
  topic: string;
  stage: string | null;
  visitedStages?: string[];
  message: string;
  steps: ResearchStep[];
  conflicts: LiveConflict[];
  counters?: ProgressCounters;
  startedAt: number | null;
  phase: LivePhase;
  error: string | null;
  reconnecting: boolean;
  retryingReport?: boolean;
  onCancel: () => void;
  onRetry: () => void;
  onEdit: () => void;
}

export function RunProgress({
  topic,
  stage,
  visitedStages = [],
  message,
  steps,
  conflicts,
  counters = EMPTY_PROGRESS_COUNTERS,
  startedAt,
  phase,
  error,
  reconnecting,
  retryingReport = false,
  onCancel,
  onRetry,
  onEdit,
}: RunProgressProps) {
  const [now, setNow] = useState(() => Date.now());
  const active = phase === "running" || phase === "cancelling";

  useEffect(() => {
    if (!active) return;
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, [active]);

  const currentIdx = Math.max(0, STAGE_ORDER.indexOf((stage || "planner") as (typeof STAGE_ORDER)[number]));
  const seen = new Set([...visitedStages, ...steps.map((s) => s.stage)]);
  const showClaims =
    counters.claims > 0 || seen.has("claims") || currentIdx >= STAGE_ORDER.indexOf("claims");

  const stats = [
    { label: "Searches", value: counters.searches },
    { label: "Pages read", value: counters.sources },
    ...(showClaims ? [{ label: "Points extracted", value: counters.claims }] : []),
    { label: "Disagreements", value: counters.conflicts },
  ];

  const finished = phase === "completed" || phase === "failed" || phase === "cancelled" || phase === "lost";

  return (
    <article aria-labelledby="live-title" className="anim-view max-w-[72ch] space-y-5">
      <Card className="relative overflow-hidden p-5 sm:p-6 space-y-4">
        {active && (
          <div className="absolute top-0 left-0 right-0 h-[3px] overflow-hidden" style={{ background: "var(--surface-2)" }} aria-hidden="true">
            <div className="progress-sweep" />
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2">
          {phase === "running" && <Badge tone="accent">Researching</Badge>}
          {phase === "cancelling" && <Badge tone="neutral">Stopping…</Badge>}
          {phase === "completed" && <Badge tone="ok">Finished</Badge>}
          {phase === "cancelled" && <Badge tone="neutral">Cancelled</Badge>}
          {phase === "failed" && <Badge tone="danger">Research failed</Badge>}
          {phase === "lost" && <Badge tone="caution">Connection lost</Badge>}
          {startedAt !== null && (
            <span className="text-sm tabular-nums" style={{ color: "var(--text-muted)" }}>
              {formatDuration(Math.max(0, now - startedAt))}
            </span>
          )}
        </div>

        <h1 id="live-title" className="text-2xl font-bold tracking-tight leading-snug">
          {topic || "Research in progress"}
        </h1>

        {active && (
          <p className="text-base" style={{ color: "var(--text-muted)" }} aria-live="polite">
            {phase === "cancelling"
              ? "Stopping research and preventing any further steps…"
              : message || "Getting started…"}
          </p>
        )}

        {phase === "cancelling" && (
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            Requests already sent to AI or search providers may finish briefly and still count toward provider usage.
          </p>
        )}

        {reconnecting && active && (
          <p className="text-sm flex items-center gap-2" style={{ color: "var(--caution-text)" }}>
            <WifiOff size={15} aria-hidden="true" /> Reconnecting to the live progress feed…
          </p>
        )}

        {phase === "completed" && (
          <div
            className="rounded-lg border p-3 text-sm space-y-1"
            style={{
              background: "var(--caution-bg)",
              borderColor: "var(--caution-border)",
              color: "var(--caution-text)",
            }}
          >
            <p className="font-semibold">Research finished and your report was saved, but it couldn't be loaded yet.</p>
            {error && <p className="break-words whitespace-pre-line">{error}</p>}
            <p>Reloading fetches the saved report only and will not run new searches or AI calls.</p>
          </div>
        )}
        {phase === "failed" && (
          <div className="rounded-lg border p-3 text-sm space-y-1" style={{ background: "var(--danger-bg)", borderColor: "var(--danger-border)", color: "var(--danger-text)" }}>
            <p className="font-semibold">The research couldn't be completed.</p>
            {error && <p className="break-words whitespace-pre-line">{error}</p>}
            <p>
              Free AI providers sometimes hit rate limits. Waiting a minute, choosing <strong>Brief</strong>, or adding
              another provider key in <code>.env</code> usually helps.
            </p>
          </div>
        )}
        {phase === "cancelled" && (
          <p className="text-sm" style={{ color: "var(--text-muted)" }}>
            You stopped this research. No report was saved and no further steps were started. Provider requests
            already in flight before stopping may still count toward usage.
          </p>
        )}
        {phase === "lost" && (
          <p className="text-sm" style={{ color: "var(--text-muted)" }}>
            The server stopped sending updates (it may have restarted). Check History in a moment, or start again.
          </p>
        )}

        <dl className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {stats.map((s) => (
            <div key={s.label} className="rounded-lg border px-3 py-2" style={{ background: "var(--bg)", borderColor: "var(--border)" }}>
              <dt className="text-xs" style={{ color: "var(--text-muted)" }}>{s.label}</dt>
              <dd className="text-lg font-bold tabular-nums">{s.value}</dd>
            </div>
          ))}
        </dl>

        <ol className="space-y-1.5" aria-label="Progress">
          {STAGE_ORDER.map((s, idx) => {
            const done =
              phase === "completed"
                ? seen.has(s) || idx <= currentIdx
                : idx < currentIdx || (finished && seen.has(s) && idx !== currentIdx);
            const skipped = idx < currentIdx && !seen.has(s);
            const current = idx === currentIdx && active;
            const failedHere = idx === currentIdx && phase === "failed";
            const latest = [...steps].reverse().find((st) => st.stage === s);
            return (
              <li key={s} className="flex items-start gap-3 text-sm" aria-current={current ? "step" : undefined}>
                <span className="mt-0.5 shrink-0" aria-hidden="true">
                  {failedHere ? (
                    <TriangleAlert size={18} style={{ color: "var(--danger-text)" }} />
                  ) : skipped ? (
                    <CircleSlash size={18} style={{ color: "var(--text-subtle)" }} />
                  ) : done ? (
                    <CheckCircle2 size={18} style={{ color: "var(--ok-text)" }} />
                  ) : current ? (
                    <Loader2 size={18} className="anim-spin" style={{ color: "var(--accent)" }} />
                  ) : (
                    <Circle size={18} style={{ color: "var(--border-strong)" }} />
                  )}
                </span>
                <span className="min-w-0">
                  <span
                    className="block font-medium"
                    style={{ color: current || done || failedHere ? "var(--text)" : "var(--text-subtle)" }}
                  >
                    {STAGE_LABELS[s]}
                    {skipped && <span className="font-normal" style={{ color: "var(--text-subtle)" }}> · skipped</span>}
                  </span>
                  {latest && (current || done) && (
                    <span className="block text-xs break-words" style={{ color: "var(--text-muted)" }}>
                      {latest.output_summary}
                    </span>
                  )}
                </span>
              </li>
            );
          })}
        </ol>

        <div className="flex flex-wrap gap-2 pt-1">
          {active ? (
            <Button
              variant="secondary"
              icon={<Square size={14} aria-hidden="true" />}
              onClick={onCancel}
              disabled={phase === "cancelling"}
            >
              {phase === "cancelling" ? "Stopping…" : "Stop research"}
            </Button>
          ) : (
            <>
              {phase === "completed" ? (
                <Button
                  variant="primary"
                  icon={<RotateCcw size={15} aria-hidden="true" />}
                  onClick={onRetry}
                  disabled={retryingReport}
                >
                  {retryingReport ? "Loading report…" : "Load saved report"}
                </Button>
              ) : (
                <Button variant="primary" icon={<RotateCcw size={15} aria-hidden="true" />} onClick={onRetry}>
                  Try again
                </Button>
              )}
              <Button icon={<PencilLine size={15} aria-hidden="true" />} onClick={onEdit}>
                Edit question
              </Button>
            </>
          )}
        </div>
      </Card>

      {conflicts.length > 0 && (
        <section className="space-y-2 anim-panel" aria-labelledby="live-conflicts">
          <h2 id="live-conflicts" className="text-sm font-semibold">
            Disagreements found so far
          </h2>
          <ul className="space-y-2">
            {conflicts.map((k) => (
              <li
                key={k.conflict_id}
                className="rounded-lg border p-3 text-sm flex flex-wrap items-center gap-2 anim-item"
                style={{ background: "var(--surface)", borderColor: k.resolved ? "var(--border)" : "var(--caution-border)" }}
              >
                <Badge tone={k.resolved ? "ok" : "caution"}>{k.resolved ? "Resolved" : "Open"}</Badge>
                <Badge tone="neutral">{CONFLICT_LABELS[k.conflict_type] || "Disagreement"}</Badge>
                <span className="font-medium">{k.topic}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {active && (
        <div className="space-y-3 px-1" aria-hidden="true">
          <div className="h-3.5 rounded-md w-11/12 skel-shimmer" />
          <div className="h-3.5 rounded-md w-5/6 skel-shimmer" />
          <div className="h-3.5 rounded-md w-2/3 skel-shimmer" />
        </div>
      )}
    </article>
  );
}
