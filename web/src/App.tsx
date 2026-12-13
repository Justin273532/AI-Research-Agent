import { useEffect, useRef, useState } from "react";
import { EvalDashboard } from "./components/EvalDashboard";
import { EvidenceGraphView } from "./components/EvidenceGraphView";
import { ReportViewer } from "./components/ReportViewer";
import { SourceDrawer } from "./components/SourceDrawer";
import { StepInspector } from "./components/StepInspector";
import { api, subscribeResearchStream } from "./lib/api";
import {
  ACCENT_OPTIONS,
  formatDateShort,
  type AccentColor,
  type ThemeMode,
} from "./lib/labels";
import type {
  BenchmarkCase,
  EvalSuiteReport,
  HealthStatus,
  ResearchReport,
  ResearchStep,
  RunSummary,
} from "./types";

type ActiveView = "research" | "history" | "quality";
type SideTab = "sources" | "steps" | "map";
type MobilePane = "report" | SideTab;

function getInitialTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem("evidentia_theme");
    if (saved === "light" || saved === "dark") return saved;
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) return "dark";
  } catch {
    // ignore storage errors
  }
  return "light";
}

function getInitialAccent(): AccentColor {
  try {
    const saved = localStorage.getItem("evidentia_accent") as AccentColor | null;
    if (saved && ACCENT_OPTIONS.some((a) => a.id === saved)) return saved;
  } catch {
    // ignore storage errors
  }
  return "blue";
}

export default function App() {
  const [view, setView] = useState<ActiveView>("research");
  const [sideTab, setSideTab] = useState<SideTab>("sources");
  const [mobilePane, setMobilePane] = useState<MobilePane>("report");

  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [accent, setAccent] = useState<AccentColor>(getInitialAccent);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const menuBtnRef = useRef<HTMLButtonElement | null>(null);

  const [topic, setTopic] = useState("");
  const [depth, setDepth] = useState<"quick" | "standard" | "deep">("standard");
  const [useCache, setUseCache] = useState(true);
  const [enableSkeptic, setEnableSkeptic] = useState(true);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [report, setReport] = useState<ResearchReport | null>(null);
  const [liveSteps, setLiveSteps] = useState<ResearchStep[]>([]);
  const [liveStage, setLiveStage] = useState<string | null>(null);
  const [liveMessage, setLiveMessage] = useState("");
  const [liveTopic, setLiveTopic] = useState("");
  const [isRunning, setIsRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [selectedSourceId, setSelectedSourceId] = useState<string | null>(null);
  const [highlightClaimId, setHighlightClaimId] = useState<string | null>(null);

  const [savedRuns, setSavedRuns] = useState<RunSummary[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarkCase[]>([]);
  const [evalRuns, setEvalRuns] = useState<EvalSuiteReport[]>([]);
  const [isRunningEval, setIsRunningEval] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-accent", accent);
    try {
      localStorage.setItem("evidentia_theme", theme);
      localStorage.setItem("evidentia_accent", accent);
    } catch {
      // ignore storage errors
    }
  }, [theme, accent]);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (
        menuOpen &&
        menuRef.current &&
        !menuRef.current.contains(e.target as Node) &&
        menuBtnRef.current &&
        !menuBtnRef.current.contains(e.target as Node)
      ) {
        setMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && menuOpen) {
        setMenuOpen(false);
        menuBtnRef.current?.focus();
      }
    };
    document.addEventListener("click", onDocClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("click", onDocClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const refreshMetadata = async () => {
    try {
      const [h, r, b, e] = await Promise.all([
        api.health(),
        api.listRuns(),
        api.getBenchmarks(),
        api.listEvals(),
      ]);
      setHealth(h);
      setSavedRuns(r);
      setBenchmarks(b);
      setEvalRuns(e);
    } catch {
      // Backend might be offline
    }
  };

  useEffect(() => {
    refreshMetadata();
  }, []);

  const handleLoadDemo = async () => {
    setErrorMsg(null);
    try {
      const res = await api.seedDemo();
      setReport(res.report);
      setTopic(res.report.topic);
      setLiveSteps(res.report.steps);
      setSelectedSourceId(res.report.sources[0]?.source_id || null);
      setHighlightClaimId(null);
      setMobilePane("report");
      setSideTab("sources");
      setView("research");
      await refreshMetadata();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not open the example report.");
    }
  };

  const handleStartResearch = async (e: React.FormEvent) => {
    e.preventDefault();
    const clean = topic.trim();
    if (!clean) {
      setErrorMsg("Enter a question first to start researching.");
      return;
    }
    if (isRunning) return;

    setErrorMsg(null);
    setIsRunning(true);
    setView("research");
    setSideTab("steps");
    setMobilePane("report");
    setLiveSteps([]);
    setLiveTopic(clean);
    setLiveStage("starting");
    setLiveMessage("Breaking down your question into search steps...");

    try {
      const { run_id } = await api.startResearch({
        topic: clean,
        depth,
        use_cache: useCache,
        enable_skeptic: enableSkeptic,
      });

      subscribeResearchStream(run_id, {
        onEvent: (ev) => {
          if (ev.stage) setLiveStage(ev.stage);
          if (ev.message) setLiveMessage(ev.message);
          if (ev.event_type === "step_logged" && ev.step) {
            setLiveSteps((prev) => [...prev, ev.step!]);
          }
        },
        onComplete: async () => {
          setIsRunning(false);
          setLiveStage(null);
          try {
            const full = await api.getRun(run_id);
            setReport(full);
            setLiveSteps(full.steps);
            setSelectedSourceId(full.sources[0]?.source_id || null);
            setHighlightClaimId(null);
            setSideTab("sources");
            setMobilePane("report");
            await refreshMetadata();
          } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : "Could not load the finished report.");
          }
        },
        onError: (msg) => {
          setIsRunning(false);
          setLiveStage(null);
          setErrorMsg(msg);
        },
      });
    } catch (err) {
      setIsRunning(false);
      setLiveStage(null);
      setErrorMsg(err instanceof Error ? err.message : "Could not start research.");
    }
  };

  const handleOpenSavedRun = async (runId: string) => {
    setErrorMsg(null);
    try {
      const full = await api.getRun(runId);
      setReport(full);
      setTopic(full.topic);
      setLiveSteps(full.steps);
      setSelectedSourceId(full.sources[0]?.source_id || null);
      setHighlightClaimId(null);
      setSideTab("sources");
      setMobilePane("report");
      setView("research");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not open saved report.");
    }
  };

  const handleSelectSource = (sourceId: string, claimId?: string) => {
    setSelectedSourceId(sourceId);
    setHighlightClaimId(claimId || null);
    setSideTab("sources");
    setMobilePane("sources");
  };

  const handleRunEval = async (limit: number) => {
    setErrorMsg(null);
    setIsRunningEval(true);
    try {
      const { job_id } = await api.runEvals({ limit, depth: "quick", use_cache: useCache });
      while (true) {
        await new Promise((r) => setTimeout(r, 2000));
        const job = await api.getEvalJob(job_id);
        if (job.status === "completed") {
          await refreshMetadata();
          break;
        }
        if (job.status === "failed") {
          throw new Error(job.error || "Quality check failed.");
        }
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Quality check failed.");
    } finally {
      setIsRunningEval(false);
    }
  };

  const showWorkspace = isRunning || Boolean(report);
  const activeSteps = isRunning ? liveSteps : report?.steps || liveSteps;

  return (
    <div className="min-h-[100dvh] flex flex-col" style={{ background: "var(--bg)", color: "var(--text)" }}>
      {/* Top Navigation */}
      <header
        className="sticky top-0 z-30 border-b surface-morph"
        style={{ background: "var(--surface)", borderColor: "var(--border)" }}
      >
        <div className="max-w-7xl mx-auto px-4 sm:px-5 py-2.5 flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            onClick={() => {
              if (!isRunning) setReport(null);
              setView("research");
            }}
            className="min-h-[44px] inline-flex items-center gap-2 text-lg font-bold tracking-tight btn-press"
            style={{ color: "var(--text)" }}
          >
            <span
              className="w-2.5 h-2.5 rounded-[3px] inline-block shrink-0 transition-colors duration-200"
              style={{ background: "var(--accent)" }}
              aria-hidden="true"
            />
            <span>Evidentia</span>
          </button>

          <nav aria-label="Main navigation" className="flex items-center gap-1 order-3 sm:order-2 w-full sm:w-auto border-t sm:border-t-0 pt-2 sm:pt-0" style={{ borderColor: "var(--border)" }}>
            {(
              [
                ["research", "Research"],
                ["history", `History (${savedRuns.length})`],
                ["quality", "Quality"],
              ] as const
            ).map(([id, label]) => {
              const active = view === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setView(id)}
                  aria-current={active ? "page" : undefined}
                  className="flex-1 sm:flex-none min-h-[44px] px-3.5 py-2 rounded-lg text-sm font-medium border btn-press"
                  style={
                    active
                      ? {
                          background: "var(--accent-soft)",
                          color: "var(--accent-soft-text)",
                          borderColor: "var(--accent-border)",
                          fontWeight: 600,
                        }
                      : {
                          background: "transparent",
                          color: "var(--text-muted)",
                          borderColor: "transparent",
                        }
                  }
                >
                  {label}
                </button>
              );
            })}
          </nav>

          <div className="relative order-2 sm:order-3">
            <button
              ref={menuBtnRef}
              type="button"
              onClick={() => setMenuOpen((o) => !o)}
              aria-expanded={menuOpen}
              aria-controls="appearance-dialog"
              aria-label="Change theme and accent color"
              className="min-h-[44px] px-3.5 py-2 rounded-lg border text-sm font-semibold inline-flex items-center gap-2 btn-press"
              style={{
                background: "var(--surface)",
                borderColor: "var(--border-strong)",
                color: "var(--text)",
              }}
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                aria-hidden="true"
                className="transition-transform duration-300"
                style={{ transform: menuOpen ? "rotate(45deg)" : "rotate(0deg)" }}
              >
                <circle cx="12" cy="12" r="4" />
                <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
              </svg>
              <span>Theme</span>
            </button>

            <div
              ref={menuRef}
              id="appearance-dialog"
              role="dialog"
              aria-label="Appearance settings"
              aria-hidden={!menuOpen}
              className={`popover-menu surface-morph absolute right-0 mt-2 w-64 rounded-xl border p-4 z-50 space-y-4 ${
                menuOpen ? "is-open" : ""
              }`}
              style={{
                background: "var(--surface)",
                borderColor: "var(--border-strong)",
                boxShadow: "var(--shadow-pop)",
              }}
            >
              <div>
                <p className="text-xs font-semibold mb-2" style={{ color: "var(--text-muted)" }}>
                  Display mode
                </p>
                <div className="grid grid-cols-2 gap-2">
                  {(["light", "dark"] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      tabIndex={menuOpen ? 0 : -1}
                      aria-pressed={theme === m}
                      onClick={() => setTheme(m)}
                      className="min-h-[44px] rounded-lg border text-sm font-medium capitalize btn-press"
                      style={
                        theme === m
                          ? {
                              background: "var(--accent-soft)",
                              color: "var(--accent-soft-text)",
                              borderColor: "var(--accent)",
                              fontWeight: 600,
                            }
                          : {
                              background: "var(--bg)",
                              color: "var(--text)",
                              borderColor: "var(--border)",
                            }
                      }
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>

              <div className="pt-4 border-t" style={{ borderColor: "var(--border)" }}>
                <p className="text-xs font-semibold mb-2" style={{ color: "var(--text-muted)" }}>
                  Accent color
                </p>
                <div className="grid grid-cols-2 gap-2">
                  {ACCENT_OPTIONS.map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      tabIndex={menuOpen ? 0 : -1}
                      aria-pressed={accent === opt.id}
                      onClick={() => setAccent(opt.id)}
                      className="min-h-[44px] px-2.5 rounded-lg border text-sm font-medium inline-flex items-center gap-2 btn-press"
                      style={
                        accent === opt.id
                          ? {
                              background: "var(--accent-soft)",
                              color: "var(--accent-soft-text)",
                              borderColor: "var(--accent)",
                              fontWeight: 600,
                            }
                          : {
                              background: "var(--bg)",
                              color: "var(--text)",
                              borderColor: "var(--border)",
                            }
                      }
                    >
                      <span
                        className="w-3.5 h-3.5 rounded-full shrink-0 border border-black/15 transition-transform duration-200"
                        style={{
                          background: opt.swatch,
                          transform: accent === opt.id ? "scale(1.18)" : "scale(1)",
                        }}
                        aria-hidden="true"
                      />
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* Smooth Collapsible Error Banner */}
      <div
        role="alert"
        aria-live="assertive"
        className={`collapse-grid ${errorMsg ? "is-open" : ""}`}
      >
        <div className="overflow-hidden">
          <div
            className="border-b px-4 py-3 text-sm"
            style={{
              background: "var(--warn-bg)",
              color: "var(--warn-text)",
              borderColor: "var(--warn-border)",
            }}
          >
            <div className="max-w-7xl mx-auto flex items-center justify-between gap-4">
              <span>{errorMsg}</span>
              <button
                type="button"
                onClick={() => setErrorMsg(null)}
                className="min-h-[44px] px-3 rounded-lg border text-sm font-semibold btn-press"
                style={{
                  background: "var(--surface)",
                  borderColor: "var(--border-strong)",
                  color: "var(--text)",
                }}
              >
                Dismiss
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Main Content */}
      <main className="flex-1 w-full">
        {view === "research" && !showWorkspace && (
          <section key="home-view" className="anim-view max-w-2xl mx-auto px-5 py-14 sm:py-20">
            <h1 className="text-3xl sm:text-4xl font-bold tracking-tight leading-tight">
              Research a topic, check every source
            </h1>
            <p className="mt-3 text-base" style={{ color: "var(--text-muted)" }}>
              Ask a question to gather sources, confirm quotes against original pages, and spot where sources disagree.
            </p>

            <form onSubmit={handleStartResearch} className="mt-7" noValidate>
              <div
                className="rounded-xl border p-2 flex flex-wrap items-center gap-2"
                style={{ background: "var(--surface)", borderColor: "var(--border-strong)" }}
              >
                <label htmlFor="home-topic" className="sr-only">
                  Research question
                </label>
                <input
                  id="home-topic"
                  type="text"
                  value={topic}
                  onChange={(e) => setTopic(e.target.value)}
                  placeholder="Ask a question, for example: Are solid-state EV batteries ready?"
                  className="flex-1 min-w-[200px] min-h-[44px] px-3 bg-transparent text-base outline-none"
                  style={{ color: "var(--text)" }}
                />
                <button
                  type="submit"
                  disabled={isRunning}
                  className="w-full sm:w-auto min-h-[44px] px-5 rounded-lg text-sm font-semibold"
                  style={{ background: "var(--accent)", color: "var(--accent-fg)" }}
                >
                  Research
                </button>
              </div>

              <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-sm" style={{ color: "var(--text-muted)" }}>
                <label htmlFor="home-depth" className="min-h-[44px] inline-flex items-center gap-2">
                  <span>Detail</span>
                  <select
                    id="home-depth"
                    value={depth}
                    onChange={(e) => setDepth(e.target.value as "quick" | "standard" | "deep")}
                    className="min-h-[38px] px-2.5 rounded-lg border text-sm"
                    style={{
                      background: "var(--surface)",
                      borderColor: "var(--border-strong)",
                      color: "var(--text)",
                    }}
                  >
                    <option value="quick">Brief</option>
                    <option value="standard">Balanced</option>
                    <option value="deep">Thorough</option>
                  </select>
                </label>

                <label htmlFor="home-skeptic" className="min-h-[44px] inline-flex items-center gap-2">
                  <input
                    id="home-skeptic"
                    type="checkbox"
                    checked={enableSkeptic}
                    onChange={(e) => setEnableSkeptic(e.target.checked)}
                    className="w-4 h-4"
                    style={{ accentColor: "var(--accent)" }}
                  />
                  <span>Check opposing views</span>
                </label>

                <label htmlFor="home-cache" className="min-h-[44px] inline-flex items-center gap-2">
                  <input
                    id="home-cache"
                    type="checkbox"
                    checked={useCache}
                    onChange={(e) => setUseCache(e.target.checked)}
                    className="w-4 h-4"
                    style={{ accentColor: "var(--accent)" }}
                  />
                  <span>Reuse saved searches</span>
                </label>
              </div>
            </form>

            <div className="mt-8 pt-6 border-t flex flex-wrap items-center gap-2.5" style={{ borderColor: "var(--border)" }}>
              <span className="text-sm mr-1" style={{ color: "var(--text-muted)" }}>
                Or try:
              </span>
              <button
                type="button"
                onClick={handleLoadDemo}
                className="min-h-[44px] px-3.5 rounded-lg border text-sm font-medium"
                style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text)" }}
              >
                Open example report
              </button>
              <button
                type="button"
                onClick={() => setTopic("What is the CAP theorem?")}
                className="min-h-[44px] px-3.5 rounded-lg border text-sm font-medium"
                style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text)" }}
              >
                What is the CAP theorem?
              </button>
              <button
                type="button"
                onClick={() => setTopic("Does coffee improve or harm heart health?")}
                className="min-h-[44px] px-3.5 rounded-lg border text-sm font-medium"
                style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text)" }}
              >
                Coffee and heart health
              </button>
            </div>
          </section>
        )}

        {view === "research" && showWorkspace && (
          <section key="workspace-view" className="anim-view">
            {/* Compact Search Bar */}
            <div className="border-b px-4 sm:px-5 py-3" style={{ background: "var(--bg)", borderColor: "var(--border)" }}>
              <form onSubmit={handleStartResearch} className="max-w-7xl mx-auto flex flex-wrap items-center gap-2.5" noValidate>
                <div
                  className="flex-1 min-w-[240px] rounded-xl border p-1 flex items-center gap-2"
                  style={{ background: "var(--surface)", borderColor: "var(--border-strong)" }}
                >
                  <label htmlFor="bar-topic" className="sr-only">
                    Ask another question
                  </label>
                  <input
                    id="bar-topic"
                    type="text"
                    value={topic}
                    onChange={(e) => setTopic(e.target.value)}
                    placeholder="Ask another question..."
                    className="flex-1 min-w-0 min-h-[40px] px-3 bg-transparent text-sm outline-none"
                    style={{ color: "var(--text)" }}
                  />
                  <button
                    type="submit"
                    disabled={isRunning}
                    className="min-h-[40px] px-4 rounded-lg text-sm font-semibold shrink-0"
                    style={{ background: "var(--accent)", color: "var(--accent-fg)" }}
                  >
                    {isRunning ? "Working..." : "Research"}
                  </button>
                </div>

                <label htmlFor="bar-depth" className="sr-only">
                  Detail level
                </label>
                <select
                  id="bar-depth"
                  value={depth}
                  onChange={(e) => setDepth(e.target.value as "quick" | "standard" | "deep")}
                  className="min-h-[44px] px-3 rounded-lg border text-sm"
                  style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
                >
                  <option value="quick">Brief</option>
                  <option value="standard">Balanced</option>
                  <option value="deep">Thorough</option>
                </select>

                <button
                  type="button"
                  disabled={isRunning}
                  onClick={() => {
                    setReport(null);
                    setTopic("");
                  }}
                  className="min-h-[44px] px-4 rounded-lg border text-sm font-semibold"
                  style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
                >
                  New
                </button>
              </form>
            </div>

            {/* Mobile/Tablet Pane Switcher */}
            <div
              role="tablist"
              aria-label="Report views"
              className="flex lg:hidden gap-1.5 px-4 py-2 border-b overflow-x-auto"
              style={{ background: "var(--surface)", borderColor: "var(--border)" }}
            >
              {(
                [
                  ["report", "Report"],
                  ["sources", "Sources"],
                  ["steps", "Steps"],
                  ["map", "Map"],
                ] as const
              ).map(([id, label]) => {
                const selected = mobilePane === id;
                return (
                  <button
                    key={id}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    onClick={() => {
                      setMobilePane(id);
                      if (id !== "report") setSideTab(id);
                    }}
                    className="min-h-[44px] px-3.5 rounded-lg text-sm font-medium border whitespace-nowrap"
                    style={
                      selected
                        ? {
                            background: "var(--accent-soft)",
                            color: "var(--accent-soft-text)",
                            borderColor: "var(--accent-border)",
                            fontWeight: 600,
                          }
                        : { background: "transparent", color: "var(--text-muted)", borderColor: "transparent" }
                    }
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            {/* Two-Column Editorial Workspace */}
            <div className="max-w-7xl mx-auto px-4 sm:px-5 py-6 grid grid-cols-1 lg:grid-cols-[minmax(0,1.75fr)_minmax(320px,1fr)] gap-8 items-start">
              <div className={mobilePane === "report" ? "block" : "hidden lg:block"}>
                <ReportViewer
                  report={report}
                  selectedSourceId={selectedSourceId}
                  onSelectSource={handleSelectSource}
                  isRunning={isRunning}
                  liveTopic={liveTopic}
                  liveStage={liveStage}
                  liveMessage={liveMessage}
                  liveStepCount={liveSteps.length}
                />
              </div>

              <aside
                aria-label="Supporting details"
                className={`rounded-xl border lg:sticky lg:top-20 lg:max-h-[calc(100dvh-6rem)] flex flex-col overflow-hidden ${
                  mobilePane !== "report" ? "flex" : "hidden lg:flex"
                }`}
                style={{ background: "var(--surface)", borderColor: "var(--border)" }}
              >
                <div
                  role="tablist"
                  aria-label="Supporting detail tabs"
                  className="hidden lg:flex gap-1 p-2 border-b shrink-0"
                  style={{ background: "var(--surface-2)", borderColor: "var(--border)" }}
                >
                  {(
                    [
                      ["sources", "Sources"],
                      ["steps", "Steps"],
                      ["map", "Map"],
                    ] as const
                  ).map(([id, label]) => {
                    const selected = sideTab === id;
                    return (
                      <button
                        key={id}
                        type="button"
                        role="tab"
                        aria-selected={selected}
                        onClick={() => {
                          setSideTab(id);
                          setMobilePane(id);
                        }}
                        className="flex-1 min-h-[40px] rounded-lg text-sm font-medium border transition-colors"
                        style={
                          selected
                            ? {
                                background: "var(--accent-soft)",
                                color: "var(--accent-soft-text)",
                                borderColor: "var(--accent-border)",
                                fontWeight: 600,
                              }
                            : { background: "transparent", color: "var(--text-muted)", borderColor: "transparent" }
                        }
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>

                <div className="p-4 overflow-y-auto flex-1">
                  {sideTab === "sources" && (
                    <SourceDrawer
                      report={report}
                      selectedSourceId={selectedSourceId}
                      highlightClaimId={highlightClaimId}
                      onSelectSource={(sid) => setSelectedSourceId(sid)}
                    />
                  )}
                  {sideTab === "steps" && (
                    <StepInspector steps={activeSteps} liveMessage={isRunning ? liveMessage : null} />
                  )}
                  {sideTab === "map" && (
                    <EvidenceGraphView report={report} theme={theme} accent={accent} onSelectSource={handleSelectSource} />
                  )}
                </div>
              </aside>
            </div>
          </section>
        )}

        {view === "history" && (
          <section key="history-view" className="anim-view max-w-4xl mx-auto px-5 py-8 space-y-4">
            <div>
              <h1 className="text-2xl font-bold tracking-tight">History</h1>
              <p className="text-sm mt-1" style={{ color: "var(--text-muted)" }}>
                Open any past report offline without making new searches.
              </p>
            </div>

            {savedRuns.length === 0 ? (
              <div
                className="rounded-xl border p-8 text-center space-y-4 anim-panel"
                style={{ background: "var(--surface)", borderColor: "var(--border)" }}
              >
                <p className="text-sm" style={{ color: "var(--text-muted)" }}>
                  No saved reports yet.
                </p>
                <button
                  type="button"
                  onClick={handleLoadDemo}
                  className="min-h-[44px] px-4 rounded-lg text-sm font-semibold btn-press"
                  style={{ background: "var(--accent)", color: "var(--accent-fg)" }}
                >
                  Open example report
                </button>
              </div>
            ) : (
              <div className="space-y-3">
                {savedRuns.map((run, idx) => (
                  <button
                    key={run.run_id}
                    type="button"
                    onClick={() => handleOpenSavedRun(run.run_id)}
                    className="w-full text-left card-lift-target anim-item"
                    style={{ animationDelay: `${Math.min(200, idx * 35)}ms` }}
                  >
                    <span
                      className="card-lift-surface rounded-xl border p-4 flex flex-wrap items-center justify-between gap-3"
                      style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text)" }}
                    >
                      <span>
                        <span className="block text-base font-semibold">{run.topic}</span>
                        <span className="block text-xs mt-1" style={{ color: "var(--text-muted)" }}>
                          {formatDateShort(run.created_at)}
                        </span>
                      </span>
                      <span className="flex items-center gap-3 text-sm tabular-nums" style={{ color: "var(--text-muted)" }}>
                        <span>
                          <strong style={{ color: "var(--text)" }}>{Math.round(run.overall_consensus * 100)}%</strong> agreement
                        </span>
                        <span>{run.sources_count} sources</span>
                        {run.conflicts_count > 0 && (
                          <span>
                            {run.conflicts_count} {run.conflicts_count === 1 ? "disagreement" : "disagreements"}
                          </span>
                        )}
                      </span>
                    </span>
                  </button>
                ))}
              </div>
            )}
          </section>
        )}

        {view === "quality" && (
          <EvalDashboard
            benchmarks={benchmarks}
            evalRuns={evalRuns}
            running={isRunningEval}
            onRunEval={handleRunEval}
          />
        )}
      </main>

      {/* Quiet Footer */}
      <footer className="border-t px-5 py-3 text-xs" style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text-muted)" }}>
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-2">
          <span>
            {health?.configured_llm_providers.length
              ? "Ready to research"
              : "Example mode ready (add an API key in .env to run live searches)"}
          </span>
          <span>Saved searches reused: {health?.cache_stats.total_calls_saved ?? 0}</span>
        </div>
      </footer>
    </div>
  );
}
