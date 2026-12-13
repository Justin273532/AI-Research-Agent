import { useMemo, useState } from "react";
import { Search, Trash2 } from "lucide-react";
import { evidenceFromSummary } from "../lib/evidence";
import { depthLabel, formatDateShort, formatRelative, pluralize } from "../lib/labels";
import { linkProps, runPath } from "../lib/router";
import type { RunSummary } from "../types";
import { Badge, Button, EmptyState } from "./ui";

interface HistoryViewProps {
  runs: RunSummary[];
  loading: boolean;
  onDelete: (runId: string) => Promise<void>;
  onLoadDemo: () => void;
}

export function HistoryView({ runs, loading, onDelete, onLoadDemo }: HistoryViewProps) {
  const [query, setQuery] = useState("");
  const [confirming, setConfirming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return q ? runs.filter((r) => r.topic.toLowerCase().includes(q)) : runs;
  }, [runs, query]);

  return (
    <section className="anim-view max-w-4xl mx-auto px-5 py-8 space-y-5" aria-labelledby="history-title">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 id="history-title" className="text-2xl font-bold tracking-tight">
            History
          </h1>
          <p className="text-sm mt-1" style={{ color: "var(--text-muted)" }}>
            {runs.length > 0
              ? `${pluralize(runs.length, "saved report")}. Opening one works offline and makes no new searches.`
              : "Reports you run are saved here."}
          </p>
        </div>
        {runs.length > 3 && (
          <label className="relative w-full sm:w-72">
            <span className="sr-only">Search reports</span>
            <Search size={16} className="absolute left-3 top-1/2 -translate-y-1/2" style={{ color: "var(--text-subtle)" }} aria-hidden="true" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search reports"
              className="w-full min-h-[44px] pl-9 pr-3 rounded-lg border text-sm outline-none"
              style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
            />
          </label>
        )}
      </div>

      {loading && runs.length === 0 ? (
        <div className="space-y-3" aria-hidden="true">
          {[0, 1, 2].map((i) => (
            <div key={i} className="h-[74px] rounded-xl skel-shimmer" />
          ))}
        </div>
      ) : runs.length === 0 ? (
        <EmptyState
          title="No saved reports yet"
          action={
            <Button variant="primary" onClick={onLoadDemo}>
              Open the example report
            </Button>
          }
        >
          Run your first question from the Research page, or explore the example to see how reports work.
        </EmptyState>
      ) : filtered.length === 0 ? (
        <EmptyState title="No matching reports">Nothing in your history matches “{query}”.</EmptyState>
      ) : (
        <ul className="space-y-3">
          {filtered.map((run, idx) => {
            const ev = evidenceFromSummary(run.overall_consensus, run.sources_count);
            const isConfirming = confirming === run.run_id;
            return (
              <li
                key={run.run_id}
                className="anim-item rounded-xl border flex items-stretch overflow-hidden card-lift-target"
                style={{ background: "var(--surface)", borderColor: "var(--border)", animationDelay: `${Math.min(200, idx * 30)}ms` }}
              >
                <a {...linkProps(runPath(run.run_id))} className="flex-1 min-w-0 p-4 block" style={{ color: "var(--text)" }}>
                  <span className="block text-base font-semibold leading-snug">{run.topic}</span>
                  <span className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs tabular-nums" style={{ color: "var(--text-muted)" }}>
                    <Badge tone={ev.tone}>{ev.label}</Badge>
                    <span>{pluralize(run.sources_count, "source")}</span>
                    {run.conflicts_count > 0 && <span>{pluralize(run.conflicts_count, "disagreement")}</span>}
                    <span>{depthLabel(run.depth)}</span>
                    <span title={formatDateShort(run.created_at)}>{formatRelative(run.created_at)}</span>
                  </span>
                </a>
                <div className="flex items-center gap-1.5 pr-3 shrink-0">
                  {isConfirming ? (
                    <>
                      <Button
                        size="sm"
                        variant="danger"
                        loading={deleting === run.run_id}
                        onClick={async () => {
                          setDeleting(run.run_id);
                          try {
                            await onDelete(run.run_id);
                          } finally {
                            setDeleting(null);
                            setConfirming(null);
                          }
                        }}
                      >
                        Delete
                      </Button>
                      <Button size="sm" variant="ghost" onClick={() => setConfirming(null)}>
                        Keep
                      </Button>
                    </>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirming(run.run_id)}
                      aria-label={`Delete report: ${run.topic}`}
                      className="w-10 h-10 inline-flex items-center justify-center rounded-lg btn-press"
                      style={{ color: "var(--text-subtle)" }}
                    >
                      <Trash2 size={16} />
                    </button>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
