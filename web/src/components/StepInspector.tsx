import { useEffect, useRef } from "react";
import { TriangleAlert } from "lucide-react";
import { STAGE_LABELS, formatDuration } from "../lib/labels";
import type { ResearchStep } from "../types";
import { Badge } from "./ui";

interface StepInspectorProps {
  steps: ResearchStep[];
  liveMessage?: string | null;
}

interface StageGroup {
  stage: string;
  steps: ResearchStep[];
  durationMs: number;
}

function groupSteps(steps: ResearchStep[]): StageGroup[] {
  const groups: StageGroup[] = [];
  for (const step of steps) {
    const last = groups[groups.length - 1];
    if (last && last.stage === step.stage) {
      last.steps.push(step);
      last.durationMs += step.duration_ms;
    } else {
      groups.push({ stage: step.stage, steps: [step], durationMs: step.duration_ms });
    }
  }
  return groups;
}

function stepErrors(step: ResearchStep): Array<{ source_id?: string; error?: string }> {
  const errs = step.metadata?.errors;
  return Array.isArray(errs) ? (errs as Array<{ source_id?: string; error?: string }>) : [];
}

export function StepInspector({ steps, liveMessage }: StepInspectorProps) {
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (liveMessage && endRef.current) endRef.current.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [steps.length, liveMessage]);

  if (steps.length === 0) {
    return (
      <p className="anim-panel rounded-xl border p-6 text-center text-sm" style={{ background: "var(--bg)", borderColor: "var(--border)", color: "var(--text-muted)" }}>
        {liveMessage || "No steps recorded yet."}
      </p>
    );
  }

  const groups = groupSteps(steps);
  const reused = steps.filter((s) => s.cache_hit).length;

  return (
    <div className="space-y-4">
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>
        Every action the researcher took, in order. {reused > 0 && `${reused} step${reused === 1 ? "" : "s"} reused saved results instead of calling an API again.`}
      </p>
      <ol className="space-y-4">
        {groups.map((group, gi) => (
          <li key={`${group.stage}-${gi}`} className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold">{STAGE_LABELS[group.stage] || group.stage}</h3>
              <span className="text-xs tabular-nums" style={{ color: "var(--text-subtle)" }}>
                {formatDuration(group.durationMs)}
              </span>
            </div>
            <ol className="space-y-1.5 border-l-2 pl-3" style={{ borderColor: "var(--border)" }}>
              {group.steps.map((step) => {
                const errors = stepErrors(step);
                const failed = /\(err:/.test(step.output_summary) || errors.length > 0;
                return (
                  <li
                    key={`${step.step_index}-${step.action}`}
                    className="anim-item rounded-lg border p-2.5 text-sm"
                    style={{ background: "var(--bg)", borderColor: failed ? "var(--caution-border)" : "var(--border)" }}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-medium leading-snug">{step.action}</span>
                      <span className="flex items-center gap-1.5 shrink-0">
                        {step.cache_hit && <Badge tone="neutral">Reused</Badge>}
                        <span className="text-xs tabular-nums" style={{ color: "var(--text-subtle)" }}>
                          {(step.duration_ms / 1000).toFixed(1)}s
                        </span>
                      </span>
                    </div>
                    {step.input_summary && step.stage === "search" && (
                      <p className="text-xs mt-0.5 italic break-words" style={{ color: "var(--text-subtle)" }}>
                        “{step.input_summary}”
                      </p>
                    )}
                    <p className="text-xs leading-relaxed mt-1 break-words" style={{ color: "var(--text-muted)" }}>
                      {step.output_summary}
                    </p>
                    {errors.length > 0 && (
                      <ul className="mt-1.5 space-y-1">
                        {errors.slice(0, 4).map((err, i) => (
                          <li key={i} className="flex gap-1.5 text-xs" style={{ color: "var(--caution-text)" }}>
                            <TriangleAlert size={12} className="shrink-0 mt-0.5" aria-hidden="true" />
                            <span className="break-words">
                              {err.source_id ? `${err.source_id}: ` : ""}
                              {String(err.error || "").slice(0, 160)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    )}
                    {step.provider && step.stage !== "search" && (
                      <p className="text-[11px] mt-1 break-all" style={{ color: "var(--text-subtle)" }}>
                        {step.provider}
                      </p>
                    )}
                  </li>
                );
              })}
            </ol>
          </li>
        ))}
      </ol>
      {liveMessage && (
        <p className="text-xs flex items-center gap-2" style={{ color: "var(--text-muted)" }} aria-live="polite">
          <span className="w-2 h-2 rounded-full anim-spin" style={{ border: "2px solid var(--accent)", borderTopColor: "transparent" }} />
          {liveMessage}
        </p>
      )}
      <div ref={endRef} />
    </div>
  );
}
