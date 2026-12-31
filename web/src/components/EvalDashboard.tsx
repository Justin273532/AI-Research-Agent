import { useState } from "react";
import { ChevronRight, FlaskConical } from "lucide-react";
import {
  getEvalLimitOptions,
  parseManualEvalLimit,
  resolveEvalLimit,
} from "../lib/eval-selection";
import type { Tone } from "../lib/evidence";
import { formatDateShort, pluralize } from "../lib/labels";
import { linkProps, runPath } from "../lib/router";
import type { BenchmarkCase, CaseEvalResult, EvalSuiteReport } from "../types";
import { Badge, Button, Card, EmptyState } from "./ui";

interface EvalDashboardProps {
  benchmarks: BenchmarkCase[];
  benchmarksLoading?: boolean;
  evalRuns: EvalSuiteReport[];
  running: boolean;
  canRun: boolean;
  onRunEval: (limit: number) => void;
}

function scoreTone(score: number): Tone {
  if (score >= 80) return "ok";
  if (score >= 60) return "neutral";
  return "caution";
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

function CaseResult({ r }: { r: CaseEvalResult }) {
  return (
    <details className="group rounded-lg border text-sm" style={{ background: "var(--bg)", borderColor: "var(--border)" }}>
      <summary className="list-none [&::-webkit-details-marker]:hidden p-3.5 flex items-start gap-3 min-h-[44px]">
        <ChevronRight size={16} className="mt-0.5 shrink-0 transition-transform group-open:rotate-90" style={{ color: "var(--text-subtle)" }} aria-hidden="true" />
        <span className="flex-1 min-w-0">
          <span className="block font-semibold leading-snug">{r.question}</span>
          <span className="block text-xs tabular-nums mt-1" style={{ color: "var(--text-muted)" }}>
            Facts found {pct(r.fact_recall)} · Citations valid {pct(r.deterministic.citation_integrity_rate)} · Quotes
            confirmed {pct(r.deterministic.quote_verification_rate)} · Disagreement check{" "}
            {r.contradiction_match ? "passed" : "missed"}
            {r.benchmark_version
              ? ` · Benchmark ${r.benchmark_version}${r.as_of_date ? ` (as of ${formatDateShort(r.as_of_date)})` : ""}`
              : ""}
          </span>
        </span>
        <Badge tone={scoreTone(r.composite_score)}>{r.composite_score}</Badge>
      </summary>
      <div className="px-3.5 pb-3.5 pl-10 space-y-3">
        {r.matched_facts.length > 0 && (
          <div>
            <p className="text-xs font-semibold" style={{ color: "var(--ok-text)" }}>Found</p>
            <ul className="list-disc pl-4 text-xs space-y-0.5" style={{ color: "var(--text-muted)" }}>
              {r.matched_facts.map((f) => <li key={f}>{f}</li>)}
            </ul>
          </div>
        )}
        {r.missing_facts.length > 0 && (
          <div>
            <p className="text-xs font-semibold" style={{ color: "var(--caution-text)" }}>Missing</p>
            <ul className="list-disc pl-4 text-xs space-y-0.5" style={{ color: "var(--text-muted)" }}>
              {r.missing_facts.map((f) => <li key={f}>{f}</li>)}
            </ul>
          </div>
        )}
        {r.triggered_myths.length > 0 && (
          <div>
            <p className="text-xs font-semibold" style={{ color: "var(--danger-text)" }}>Repeated a known myth</p>
            <ul className="list-disc pl-4 text-xs space-y-0.5" style={{ color: "var(--text-muted)" }}>
              {r.triggered_myths.map((f) => <li key={f}>{f}</li>)}
            </ul>
          </div>
        )}
        {r.judge_notes && (
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            <strong>Grader notes:</strong> {r.judge_notes}
          </p>
        )}
        <a {...linkProps(runPath(r.run_id))} className="inline-block text-xs font-semibold" style={{ color: "var(--accent)" }}>
          Open this report
        </a>
      </div>
    </details>
  );
}

export function EvalDashboard({
  benchmarks,
  benchmarksLoading = false,
  evalRuns,
  running,
  canRun,
  onRunEval,
}: EvalDashboardProps) {
  const total = benchmarks.length;
  const [manualLimit, setManualLimit] = useState<number | null>(null);
  const effectiveLimit = resolveEvalLimit(total, manualLimit);
  const countOptions = getEvalLimitOptions(total);

  return (
    <section className="anim-view max-w-4xl mx-auto px-5 py-8 space-y-7" aria-labelledby="quality-title">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-xl">
          <h1 id="quality-title" className="text-2xl font-bold tracking-tight">
            Quality checks
          </h1>
          <p className="text-sm mt-1" style={{ color: "var(--text-muted)" }}>
            Runs the researcher on questions with known answers and grades the reports: facts found, valid citations,
            confirmed quotes, and whether real disagreements were spotted.
          </p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <label htmlFor="eval-count" className="sr-only">
            Number of test questions
          </label>
          <select
            id="eval-count"
            value={effectiveLimit === null ? "" : String(effectiveLimit)}
            disabled={running || effectiveLimit === null}
            onChange={(e) => {
              const parsed = parseManualEvalLimit(e.target.value, total);
              if (parsed !== null) setManualLimit(parsed);
            }}
            className="min-h-[44px] px-3 rounded-lg border text-sm"
            style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
          >
            {countOptions.length === 0 ? (
              <option value="">{benchmarksLoading ? "Loading questions…" : "No test questions"}</option>
            ) : (
              countOptions.map((n) => (
                <option key={n} value={n}>
                  {n === total && total > 1 ? `All ${n} questions` : pluralize(n, "question")}
                </option>
              ))
            )}
          </select>
          <Button
            variant="primary"
            loading={running}
            disabled={!canRun || running || effectiveLimit === null}
            onClick={() => {
              if (effectiveLimit !== null) onRunEval(effectiveLimit);
            }}
            icon={<FlaskConical size={16} aria-hidden="true" />}
          >
            {running ? "Running checks…" : "Run checks"}
          </Button>
        </div>
      </div>

      {!canRun && (
        <p className="text-sm rounded-lg border p-3" style={{ background: "var(--caution-bg)", borderColor: "var(--caution-border)", color: "var(--caution-text)" }}>
          Quality checks run real research, so they need an AI provider key in <code>.env</code>.
        </p>
      )}
      {running && (
        <p className="text-sm rounded-lg border p-3" style={{ background: "var(--accent-soft)", borderColor: "var(--accent-border)", color: "var(--accent-soft-text)" }} aria-live="polite">
          Each question runs a full Brief research, so this takes about a minute per question. You can keep using the app;
          results appear here when done.
        </p>
      )}

      <div className="space-y-3">
        <h2 className="text-lg font-bold">Results</h2>
        {evalRuns.length === 0 ? (
          <EmptyState title="No results yet">Run the checks to get a baseline score you can compare after changes.</EmptyState>
        ) : (
          evalRuns.map((suite) => (
            <Card key={suite.eval_id} className="p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <p className="text-sm font-semibold">
                    {formatDateShort(suite.created_at)}
                    <span className="ml-2 text-xs font-normal" style={{ color: "var(--text-muted)" }}>
                      {suite.benchmark_suite_version
                        ? `Evaluated ${suite.benchmark_suite_version}${
                            suite.benchmark_as_of_date ? ` · as of ${formatDateShort(suite.benchmark_as_of_date)}` : ""
                          }`
                        : "Legacy unversioned baseline"}
                      {suite.fixture_suite_version &&
                      suite.fixture_suite_version !== suite.benchmark_suite_version
                        ? ` (fixture ${suite.fixture_suite_version})`
                        : ""}
                    </span>
                  </p>
                  <p className="text-xs tabular-nums" style={{ color: "var(--text-muted)" }}>
                    {suite.fixture_total_cases && suite.results.length < suite.fixture_total_cases
                      ? `${suite.results.length} of ${suite.fixture_total_cases} questions`
                      : pluralize(suite.results.length, "question")}{" "}
                    · Facts {pct(suite.average_fact_recall)} · Citations{" "}
                    {pct(suite.average_citation_integrity)} · Disagreements {pct(suite.contradiction_accuracy)}
                  </p>
                </div>
                <Badge tone={scoreTone(suite.average_composite_score)} className="text-sm px-2.5 py-1">
                  Score {suite.average_composite_score} / 100
                </Badge>
              </div>
              <div className="space-y-2">
                {suite.results.map((r) => (
                  <CaseResult key={`${suite.eval_id}-${r.case_id}`} r={r} />
                ))}
              </div>
            </Card>
          ))
        )}
      </div>

      <details className="group space-y-3">
        <summary className="list-none [&::-webkit-details-marker]:hidden inline-flex items-center gap-2 min-h-[44px] text-lg font-bold">
          <ChevronRight size={18} className="transition-transform group-open:rotate-90" aria-hidden="true" />
          Test questions ({total})
        </summary>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {benchmarks.map((b) => (
            <Card key={b.case_id} className="p-4 space-y-2 text-sm">
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge tone={b.expect_contradiction ? "caution" : "neutral"}>
                  {b.expect_contradiction ? "Should find a disagreement" : "Settled topic"}
                </Badge>
                {b.time_sensitive && <Badge tone="neutral">Time-sensitive</Badge>}
                {(b.ground_truth_version && b.ground_truth_version !== "unversioned") && (
                  <Badge tone="neutral">
                    {b.ground_truth_version}
                    {b.as_of_date ? ` · as of ${formatDateShort(b.as_of_date)}` : ""}
                  </Badge>
                )}
              </div>
              <p className="font-semibold">{b.question}</p>
              <ul className="list-disc pl-4 space-y-1 text-xs" style={{ color: "var(--text-muted)" }}>
                {b.expected_facts.map((f, i) => (
                  <li key={i}>{f}</li>
                ))}
              </ul>
              {b.review_policy && (
                <p className="text-xs pt-1 border-t" style={{ color: "var(--text-subtle)", borderColor: "var(--border)" }}>
                  <strong>Review policy:</strong> {b.review_policy}
                </p>
              )}
            </Card>
          ))}
        </div>
      </details>
    </section>
  );
}
