import { useState } from "react";
import { formatDateShort } from "../lib/labels";
import type { BenchmarkCase, EvalSuiteReport } from "../types";

interface EvalDashboardProps {
  benchmarks: BenchmarkCase[];
  evalRuns: EvalSuiteReport[];
  running: boolean;
  onRunEval: (limit: number) => Promise<void>;
}

export function EvalDashboard({ benchmarks, evalRuns, running, onRunEval }: EvalDashboardProps) {
  const [limit, setLimit] = useState(2);

  return (
    <section className="anim-view max-w-4xl mx-auto px-5 py-8 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Quality checks</h1>
          <p className="text-sm mt-1" style={{ color: "var(--text-muted)" }}>
            Test reports against questions with known answers to track accuracy.
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <label htmlFor="eval-count" className="sr-only">
            Number of test questions
          </label>
          <select
            id="eval-count"
            value={limit}
            onChange={(e) => setLimit(Number(e.target.value))}
            className="min-h-[44px] px-3 rounded-lg border text-sm"
            style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
          >
            <option value={1}>1 question</option>
            <option value={2}>2 questions</option>
            <option value={3}>3 questions</option>
            <option value={5}>All 5 questions</option>
          </select>
          <button
            type="button"
            disabled={running}
            onClick={() => onRunEval(limit)}
            className="min-h-[44px] px-4 rounded-lg text-sm font-semibold btn-press"
            style={{ background: "var(--accent)", color: "var(--accent-fg)" }}
          >
            {running ? "Running checks..." : "Run checks"}
          </button>
        </div>
      </div>

      {evalRuns.length > 0 && (
        <div className="space-y-3">
          <h2 className="text-lg font-bold">Recent results</h2>
          {evalRuns.map((suite) => (
            <div
              key={suite.eval_id}
              className="rounded-xl border p-4 space-y-3"
              style={{ background: "var(--surface)", borderColor: "var(--border)" }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                <span style={{ color: "var(--text-muted)" }}>{formatDateShort(suite.created_at)}</span>
                <span
                  className="text-xs font-semibold px-2.5 py-1 rounded-md border tabular-nums"
                  style={{ background: "var(--ok-bg)", color: "var(--ok-text)", borderColor: "var(--ok-border)" }}
                >
                  Score: {suite.average_composite_score} / 100
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {suite.results.map((r) => (
                  <div
                    key={r.case_id}
                    className="rounded-lg border p-3.5 text-sm space-y-1.5"
                    style={{ background: "var(--bg)", borderColor: "var(--border)" }}
                  >
                    <div className="flex items-start justify-between gap-2 font-semibold">
                      <span>{r.question}</span>
                      <span className="tabular-nums shrink-0">{r.composite_score}</span>
                    </div>
                    <div className="text-xs tabular-nums" style={{ color: "var(--text-muted)" }}>
                      Facts found: {Math.round(r.fact_recall * 100)}% · Sources valid:{" "}
                      {Math.round(r.deterministic.citation_integrity_rate * 100)}% · Disagreements:{" "}
                      {r.contradiction_match ? "Passed" : "Missed"}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="space-y-3">
        <h2 className="text-lg font-bold">Test questions ({benchmarks.length})</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {benchmarks.map((b) => (
            <div
              key={b.case_id}
              className="rounded-xl border p-4 space-y-2 text-sm"
              style={{ background: "var(--surface)", borderColor: "var(--border)" }}
            >
              <div>
                <span
                  className="inline-flex text-xs font-semibold px-2 py-0.5 rounded-md border"
                  style={
                    b.expect_contradiction
                      ? { background: "var(--warn-bg)", color: "var(--warn-text)", borderColor: "var(--warn-border)" }
                      : { background: "var(--ok-bg)", color: "var(--ok-text)", borderColor: "var(--ok-border)" }
                  }
                >
                  {b.expect_contradiction ? "Checks disagreements" : "Settled topic"}
                </span>
              </div>
              <p className="font-semibold">{b.question}</p>
              <ul className="list-disc pl-4 space-y-1 text-xs" style={{ color: "var(--text-muted)" }}>
                {b.expected_facts.map((f, i) => (
                  <li key={i}>{f}</li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
