import { useEffect, useState } from "react";
import { CheckCircle2, Circle, CircleSlash, Loader2, PencilLine, RotateCcw, Square, TriangleAlert, WifiOff } from "lucide-react";
import { CONFLICT_LABELS, STAGE_LABELS, STAGE_ORDER, formatDuration } from "../lib/labels";
import type { ResearchStep } from "../types";
import { Badge, Button, Card } from "./ui";

export type LivePhase = "running" | "cancelling" | "failed" | "cancelled" | "lost";

export interface LiveConflict {
  conflict_id: string;
  topic: string;
  conflict_type: string;
  resolved: boolean;
}

interface RunProgressProps {
  topic: string;
  stage: string | null;
  message: string;
  steps: ResearchStep[];
  conflicts: LiveConflict[];
  startedAt: number | null;
  phase: LivePhase;
  error: string | null;
  reconnecting: boolean;
  onCancel: () => void;
  onRetry: () => void;
  onEdit: () => void;
}

function lastNumber(steps: ResearchStep[], re: RegExp): number | null {
  for (let i = steps.length - 1; i >= 0; i--) {
    const m = steps[i].output_summary.match(re);
    if (m) return Number(m[1]);
  }
  return null;
}

export function RunProgress({
  topic,
  stage,
  message,
  steps,
  conflicts,
  startedAt,
  phase,
  error,
  reconnecting,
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
  const seen = new Set(steps.map((s) => s.stage));
  const searches = steps.filter((s) => /search/i.test(s.action)).length;
  const sources = steps
    .filter((s) => s.stage === "extract" || s.action === "Extract counter-evidence claims")
    .reduce((acc, s) => {
      const m = s.output_summary.match(/(\d+) clean sources|(\d+) new skeptical sources/) || s.input_summary.match(/(\d+) new skeptical sources/);
      return acc + (m ? Number(m[1] || m[2]) : 0);
    }, 0);
  const claims = lastNumber(steps, /(\d+) claims extracted/);

  const stats = [
    { label: "Searches", value: searches },
    { label: "Pages read", value: sources },
    ...(claims !== null ? [{ label: "Points extracted", value: claims }] : []),
    { label: "Disagreements", value: conflicts.length },
  ];

  const finished = phase === "failed" || phase === "cancelled" || phase === "lost";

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
          {phase === "cancelled" && <Badge tone="neutral">Cancelled</Badge>}
          {phase === "failed" && <Badge tone="danger">Research failed</Badge>}
          {phase === "lost" && <Badge tone="caution">Connection lost</Badge>}
          {startedAt && (
            <span className="text-sm tabular-nums" style={{ color: "var(--text-muted)" }}>
              {formatDuration(now - startedAt)}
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
            const done = idx < currentIdx || (finished && seen.has(s) && idx !== currentIdx);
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
              <Button variant="primary" icon={<RotateCcw size={15} aria-hidden="true" />} onClick={onRetry}>
                Try again
              </Button>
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
