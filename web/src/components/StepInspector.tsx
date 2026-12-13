import { useEffect, useRef } from "react";
import { STAGE_LABELS } from "../lib/labels";
import type { ResearchStep } from "../types";

interface StepInspectorProps {
  steps: ResearchStep[];
  liveMessage?: string | null;
}

export function StepInspector({ steps, liveMessage }: StepInspectorProps) {
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (liveMessage && endRef.current) {
      endRef.current.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [steps.length, liveMessage]);

  if (steps.length === 0) {
    return (
      <div
        className="anim-panel rounded-xl border p-6 text-center text-sm"
        style={{ background: "var(--bg)", borderColor: "var(--border)", color: "var(--text-muted)" }}
      >
        {liveMessage || "No steps recorded yet."}
      </div>
    );
  }

  return (
    <div className="space-y-2.5">
      {steps.map((step, idx) => (
        <div
          key={`${step.step_index}-${step.action}`}
          className="anim-item rounded-lg border p-3 text-sm surface-morph"
          style={{
            background: "var(--bg)",
            borderColor: "var(--border)",
            animationDelay: liveMessage ? "0ms" : `${Math.min(180, idx * 25)}ms`,
          }}
        >
          <div className="flex items-center justify-between gap-2 mb-1">
            <span className="font-semibold">{STAGE_LABELS[step.stage] || step.action}</span>
            <span className="text-xs tabular-nums" style={{ color: "var(--text-muted)" }}>
              {step.cache_hit ? "Saved · " : ""}
              {(step.duration_ms / 1000).toFixed(1)}s
            </span>
          </div>
          <p className="text-xs leading-relaxed" style={{ color: "var(--text-muted)" }}>
            {step.output_summary}
          </p>
        </div>
      ))}
      <div ref={endRef} />
    </div>
  );
}
