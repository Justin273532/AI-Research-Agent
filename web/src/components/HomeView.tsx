import type { RefObject } from "react";
import { BookOpenCheck, ExternalLink, KeyRound, Scale, Search, ShieldCheck } from "lucide-react";
import { evidenceFromSummary } from "../lib/evidence";
import { formatRelative, pluralize, resolveDepthBudgetStatus } from "../lib/labels";
import { linkProps, runPath } from "../lib/router";
import type { HealthStatus, RunSummary } from "../types";
import { ResearchForm, type ResearchOptions } from "./ResearchForm";
import { Badge, Button } from "./ui";

interface HomeViewProps {
  inputRef: RefObject<HTMLInputElement>;
  health: HealthStatus | null;
  healthError: boolean;
  topic: string;
  onTopicChange: (t: string) => void;
  options: ResearchOptions;
  onOptionsChange: (o: ResearchOptions) => void;
  onSubmit: () => void;
  starting: boolean;
  onLoadDemo: () => void;
  recentRuns: RunSummary[];
}

const EXAMPLES = [
  "Are solid-state EV batteries commercially viable yet?",
  "Does intermittent fasting work better than calorie counting?",
  "What does the CAP theorem actually say?",
];

function SetupCard({ onLoadDemo }: { onLoadDemo: () => void }) {
  return (
    <section
      aria-labelledby="setup-heading"
      className="rounded-2xl border p-5 space-y-4 anim-panel"
      style={{ background: "var(--surface)", borderColor: "var(--caution-border)" }}
    >
      <div className="flex items-start gap-3">
        <span className="shrink-0 w-9 h-9 rounded-lg inline-flex items-center justify-center" style={{ background: "var(--caution-bg)", color: "var(--caution-text)" }}>
          <KeyRound size={18} aria-hidden="true" />
        </span>
        <div>
          <h2 id="setup-heading" className="text-base font-bold">
            Connect a free AI provider to research live
          </h2>
          <p className="text-sm mt-1" style={{ color: "var(--text-muted)" }}>
            No credit card needed. You can explore the example report right now.
          </p>
        </div>
      </div>
      <ol className="text-sm space-y-2 list-decimal pl-5" style={{ color: "var(--text-muted)" }}>
        <li>
          Get a free key from{" "}
          <a href="https://aistudio.google.com/apikey" target="_blank" rel="noopener noreferrer" className="font-semibold underline underline-offset-2" style={{ color: "var(--accent)" }}>
            Google AI Studio <ExternalLink size={12} className="inline" aria-hidden="true" />
          </a>{" "}
          or{" "}
          <a href="https://console.groq.com/keys" target="_blank" rel="noopener noreferrer" className="font-semibold underline underline-offset-2" style={{ color: "var(--accent)" }}>
            Groq <ExternalLink size={12} className="inline" aria-hidden="true" />
          </a>
          .
        </li>
        <li>
          Copy <code className="px-1 rounded" style={{ background: "var(--surface-2)" }}>.env.example</code> to{" "}
          <code className="px-1 rounded" style={{ background: "var(--surface-2)" }}>.env</code> and paste it as{" "}
          <code className="px-1 rounded" style={{ background: "var(--surface-2)" }}>GEMINI_API_KEY</code> or{" "}
          <code className="px-1 rounded" style={{ background: "var(--surface-2)" }}>GROQ_API_KEY</code>.
        </li>
        <li>
          Restart <code className="px-1 rounded" style={{ background: "var(--surface-2)" }}>evidentia serve</code> and reload this page.
        </li>
      </ol>
      <Button variant="primary" onClick={onLoadDemo} icon={<BookOpenCheck size={16} aria-hidden="true" />}>
        Open the example report
      </Button>
    </section>
  );
}

export function HomeView({
  inputRef,
  health,
  healthError,
  topic,
  onTopicChange,
  options,
  onOptionsChange,
  onSubmit,
  starting,
  onLoadDemo,
  recentRuns,
}: HomeViewProps) {
  const noProviders = Boolean(health && health.configured_llm_providers.length === 0);
  const disabledReason = healthError
    ? "Can't reach the Evidentia server. Start it with `evidentia serve`."
    : noProviders
    ? "Add a free API key to run live research (see below)."
    : null;

  return (
    <section className="anim-view max-w-2xl mx-auto px-5 pt-10 pb-16 sm:pt-16 space-y-8">
      <div className="space-y-3">
        <h1 className="text-3xl sm:text-[2.6rem] font-bold tracking-tight leading-[1.1]">
          Research a question.
          <br />
          <span style={{ color: "var(--text-muted)" }}>Check every source.</span>
        </h1>
        <p className="text-base sm:text-lg" style={{ color: "var(--text-muted)" }}>
          Evidentia reads many sources, confirms each quote against the original page, and shows you exactly where
          sources disagree.
        </p>
      </div>

      <ResearchForm
        ref={inputRef}
        variant="hero"
        topic={topic}
        onTopicChange={onTopicChange}
        options={options}
        onOptionsChange={onOptionsChange}
        onSubmit={onSubmit}
        busy={starting}
        depthBudgets={health?.depth_budgets}
        depthBudgetStatus={resolveDepthBudgetStatus(health, healthError)}
        disabledReason={disabledReason}
      />

      {noProviders && <SetupCard onLoadDemo={onLoadDemo} />}

      <div className="space-y-2.5">
        <p className="text-sm font-semibold" style={{ color: "var(--text-muted)" }}>
          Try an example
        </p>
        <div className="flex flex-wrap gap-2">
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              type="button"
              onClick={() => {
                onTopicChange(ex);
                inputRef.current?.focus();
              }}
              className="min-h-[40px] px-3.5 rounded-full border text-sm text-left btn-press"
              style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text)" }}
            >
              {ex}
            </button>
          ))}
          {!noProviders && (
            <button
              type="button"
              onClick={onLoadDemo}
              className="min-h-[40px] px-3.5 rounded-full border text-sm font-semibold btn-press"
              style={{ background: "var(--accent-soft)", borderColor: "var(--accent-border)", color: "var(--accent-soft-text)" }}
            >
              Open the example report
            </button>
          )}
        </div>
      </div>

      {recentRuns.length > 0 && (
        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <p className="text-sm font-semibold" style={{ color: "var(--text-muted)" }}>
              Recent reports
            </p>
            <a {...linkProps("/history")} className="text-sm font-semibold" style={{ color: "var(--accent)" }}>
              See all
            </a>
          </div>
          <ul className="space-y-2">
            {recentRuns.slice(0, 3).map((run) => {
              const ev = evidenceFromSummary(run.overall_consensus, run.sources_count);
              return (
                <li key={run.run_id}>
                  <a
                    {...linkProps(runPath(run.run_id))}
                    className="card-lift-target block"
                  >
                    <span
                      className="card-lift-surface rounded-xl border px-4 py-3 flex flex-wrap items-center justify-between gap-2"
                      style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text)" }}
                    >
                      <span className="font-medium line-clamp-1 min-w-0">{run.topic}</span>
                      <span className="flex items-center gap-2 text-xs" style={{ color: "var(--text-muted)" }}>
                        <Badge tone={ev.tone}>{ev.label}</Badge>
                        <span>{pluralize(run.sources_count, "source")}</span>
                        <span>{formatRelative(run.created_at)}</span>
                      </span>
                    </span>
                  </a>
                </li>
              );
            })}
          </ul>
        </div>
      )}

      <ul className="grid sm:grid-cols-3 gap-3 pt-2">
        {[
          { icon: <Search size={18} aria-hidden="true" />, title: "Many sources", text: "Web, Wikipedia, arXiv papers and practitioner discussions." },
          { icon: <ShieldCheck size={18} aria-hidden="true" />, title: "Quotes confirmed", text: "Every quote is matched against the page it came from." },
          { icon: <Scale size={18} aria-hidden="true" />, title: "Both sides", text: "Disagreements are shown side by side, never smoothed over." },
        ].map((f) => (
          <li key={f.title} className="rounded-xl border p-4 space-y-1.5" style={{ background: "var(--surface)", borderColor: "var(--border)" }}>
            <span style={{ color: "var(--accent)" }}>{f.icon}</span>
            <p className="text-sm font-semibold">{f.title}</p>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              {f.text}
            </p>
          </li>
        ))}
      </ul>
    </section>
  );
}
