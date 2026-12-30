import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ArrowRight, Loader2, Plus, X } from "lucide-react";
import { AppHeader } from "./components/AppHeader";
import { EvalDashboard } from "./components/EvalDashboard";
import { EvidenceGraphView } from "./components/EvidenceGraphView";
import { HistoryView } from "./components/HistoryView";
import { HomeView } from "./components/HomeView";
import { ReportViewer } from "./components/ReportViewer";
import { ResearchForm, type ResearchOptions } from "./components/ResearchForm";
import { RunProgress, type LivePhase } from "./components/RunProgress";
import { SourceDrawer } from "./components/SourceDrawer";
import { StepInspector } from "./components/StepInspector";
import { Button, EmptyState, Tabs } from "./components/ui";
import { ApiError, api, subscribeResearchStream, type Depth } from "./lib/api";
import {
  resolvePerReportMapState,
  syncSavedMapSelection,
  type PerReportMapViewState,
} from "./lib/evidence-map";
import { ACCENT_OPTIONS, resolveDepthBudgetStatus, type AccentColor, type ThemeMode, type ThemePreference } from "./lib/labels";
import {
  applyProgressEvent,
  connectResumableRunStream,
  createInitialLiveProgress,
  getRetryActionForPhase,
  isTerminalLivePhase,
  parseEpochSecondsToMs,
  type LiveProgressState,
} from "./lib/live-progress";
import {
  buildResearchStartPayload,
  loadResearchOptions,
  saveResearchOptions,
} from "./lib/research-options";
import { linkProps, parseRoute, runPath, useRoute } from "./lib/router";
import { loadCurrentReport, StreamGeneration } from "./lib/run-state";
import type {
  BenchmarkCase,
  EvalSuiteReport,
  HealthStatus,
  ResearchReport,
  RunSummary,
} from "./types";

type SideTab = "sources" | "steps" | "map";
type MobilePane = "report" | SideTab;

interface LiveRun extends LiveProgressState {
  runId: string;
  topic: string;
  phase: LivePhase;
  error: string | null;
  reconnecting: boolean;
  options: ResearchOptions;
}

const EVAL_JOB_KEY = "evidentia_eval_job";

function readStorage(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // storage unavailable (private mode): preferences just won't persist
  }
}

function initialThemePref(): ThemePreference {
  const saved = readStorage("evidentia_theme");
  return saved === "light" || saved === "dark" ? saved : "system";
}

function initialAccent(): AccentColor {
  const saved = readStorage("evidentia_accent") as AccentColor | null;
  return saved && ACCENT_OPTIONS.some((a) => a.id === saved) ? saved : "blue";
}

const isDesktop = () => window.matchMedia("(min-width: 1024px)").matches;

export default function App() {
  const [route, nav] = useRoute();

  // ---------- Appearance ----------
  const [themePref, setThemePref] = useState<ThemePreference>(initialThemePref);
  const [systemDark, setSystemDark] = useState(() =>
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-color-scheme: dark)").matches
      : false
  );
  const [accent, setAccent] = useState<AccentColor>(initialAccent);
  const theme: ThemeMode = themePref === "system" ? (systemDark ? "dark" : "light") : themePref;

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = (e?: MediaQueryListEvent) => setSystemDark(e ? e.matches : mq.matches);
    setSystemDark(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useLayoutEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-accent", accent);
  }, [theme, accent]);

  useEffect(() => {
    writeStorage("evidentia_theme", themePref);
    writeStorage("evidentia_accent", accent);
  }, [themePref, accent]);

  // ---------- App data ----------
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [historyRevision, setHistoryRevision] = useState(0);
  const [benchmarks, setBenchmarks] = useState<BenchmarkCase[]>([]);
  const [benchmarksLoading, setBenchmarksLoading] = useState(true);
  const [evalRuns, setEvalRuns] = useState<EvalSuiteReport[]>([]);

  const refreshMetadata = useCallback(async () => {
    const [h, r, b, e] = await Promise.allSettled([api.health(), api.listRuns(5), api.getBenchmarks(), api.listEvals()]);
    if (h.status === "fulfilled") {
      setHealth(h.value);
      setHealthError(false);
    } else {
      setHealthError(true);
    }
    if (r.status === "fulfilled") setRuns(r.value);
    if (b.status === "fulfilled") setBenchmarks(b.value);
    setBenchmarksLoading(false);
    if (e.status === "fulfilled") setEvalRuns(e.value);
  }, []);

  useEffect(() => {
    refreshMetadata();
  }, [refreshMetadata]);

  // ---------- Feedback ----------
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [toast, setToast] = useState<{ id: number; message: string } | null>(null);
  const showToast = useCallback((message: string) => setToast({ id: Date.now(), message }), []);
  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 3200);
    return () => window.clearTimeout(t);
  }, [toast]);

  // ---------- Research form ----------
  const [topic, setTopic] = useState("");
  const [options, setOptions] = useState<ResearchOptions>(() => loadResearchOptions());
  const [starting, setStarting] = useState(false);
  const startingRef = useRef(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    saveResearchOptions(options);
  }, [options]);

  // ---------- Report + live run ----------
  const [report, setReport] = useState<ResearchReport | null>(null);
  const reportRef = useRef<ResearchReport | null>(null);
  reportRef.current = report;
  const [reportLoading, setReportLoading] = useState(false);
  const [reloadingReport, setReloadingReport] = useState(false);
  const reloadingReportRef = useRef(false);
  const [reportError, setReportError] = useState<string | null>(null);
  const [live, setLive] = useState<LiveRun | null>(null);
  const streamCleanup = useRef<(() => void) | null>(null);
  const streamGeneration = useRef(new StreamGeneration());
  const liveRef = useRef<LiveRun | null>(null);
  liveRef.current = live;

  const [sideTab, setSideTab] = useState<SideTab>("sources");
  const [mobilePane, setMobilePane] = useState<MobilePane>("report");
  const [selection, setSelection] = useState<{ sourceId: string | null; claimId: string | null; focusNonce: number }>({
    sourceId: null,
    claimId: null,
    focusNonce: 0,
  });
  const selectionFocusNonceRef = useRef(0);
  const [showMobileBar, setShowMobileBar] = useState(false);
  const asideBodyRef = useRef<HTMLDivElement | null>(null);
  const savedMapStateRef = useRef<PerReportMapViewState | null>(null);

  const updateLive = useCallback((runId: string, patch: (prev: LiveRun) => LiveRun) => {
    setLive((prev) => (prev && prev.runId === runId ? patch(prev) : prev));
  }, []);

  const isRunOnRoute = (runId: string) => {
    const current = parseRoute(window.location.pathname);
    return current.name === "run" && current.runId === runId;
  };
  const loadReport = useCallback(
    (runId: string, isCurrent: () => boolean) =>
      loadCurrentReport(runId, api.getRun, () => isCurrent() && isRunOnRoute(runId), (full) => {
        if (savedMapStateRef.current?.runId !== full.run_id) {
          savedMapStateRef.current = null;
        }
        setReport(full);
        setReportError(null);
        setTopic(full.topic);
        setSelection({ sourceId: null, claimId: null, focusNonce: 0 });
        setSideTab("sources");
        setMobilePane("report");
      }),
    []
  );

  const attachStream = useCallback(
    (runId: string, runTopic: string, runOptions: ResearchOptions, startedAt: number | null) => {
      const isCurrent = streamGeneration.current.begin();
      streamCleanup.current?.();
      setLive({
        runId,
        topic: runTopic,
        ...createInitialLiveProgress(startedAt),
        phase: "running",
        error: null,
        reconnecting: false,
        options: runOptions,
      });
      setSideTab("steps");

      streamCleanup.current = connectResumableRunStream({
        runId,
        isCurrent,
        subscribe: subscribeResearchStream,
        fetchStatus: api.researchStatus,
        onEvent: (ev, eventId) => {
          updateLive(runId, (prev) => applyProgressEvent(prev, ev, eventId));
        },
        onStartedAt: (startedAtMs) => {
          updateLive(runId, (prev) =>
            prev.startedAt === null && !isTerminalLivePhase(prev.phase)
              ? { ...prev, startedAt: startedAtMs }
              : prev
          );
        },
        onComplete: async () => {
          if (!isCurrent()) return;
          try {
            if (isRunOnRoute(runId)) await loadReport(runId, isCurrent);
            if (!isCurrent()) return;
            setLive((prev) => (prev?.runId === runId ? null : prev));
            showToast("Report ready");
          } catch (err) {
            if (!isCurrent()) return;
            updateLive(runId, (prev) =>
              isTerminalLivePhase(prev.phase)
                ? prev
                : {
                    ...prev,
                    phase: "completed",
                    error: err instanceof Error ? err.message : "Could not load the finished report.",
                    reconnecting: false,
                  }
            );
          }
          setHistoryRevision((v) => v + 1);
          refreshMetadata();
        },
        onError: (msg) => {
          updateLive(runId, (prev) =>
            isTerminalLivePhase(prev.phase)
              ? prev
              : { ...prev, phase: "failed", error: msg, reconnecting: false }
          );
          refreshMetadata();
        },
        onCancelled: () => {
          updateLive(runId, (prev) =>
            isTerminalLivePhase(prev.phase)
              ? prev
              : { ...prev, phase: "cancelled", reconnecting: false }
          );
          refreshMetadata();
        },
        onLost: () => {
          updateLive(runId, (prev) =>
            isTerminalLivePhase(prev.phase) ? prev : { ...prev, phase: "lost", reconnecting: false }
          );
        },
        onConnectionChange: (reconnecting) => {
          updateLive(runId, (prev) =>
            isTerminalLivePhase(prev.phase) ? prev : { ...prev, reconnecting }
          );
        },
      });
    },
    [loadReport, refreshMetadata, showToast, updateLive]
  );

  useEffect(() => () => {
    streamGeneration.current.invalidate();
    streamCleanup.current?.();
  }, []);

  const startResearch = useCallback(
    async (topicOverride?: string, optionOverride?: Partial<ResearchOptions>) => {
      if (startingRef.current) return;
      if (liveRef.current?.phase === "running" || liveRef.current?.phase === "cancelling") {
        setErrorMsg("A research run is already tracked in this window. Finish or cancel it before starting another.");
        return;
      }
      const clean = (topicOverride ?? topic).trim();
      if (clean.length < 3) {
        setErrorMsg("Enter a question of at least 3 characters to start researching.");
        return;
      }
      const runOptions = { ...options, ...optionOverride };
      const payload = buildResearchStartPayload(clean, options, optionOverride);
      setErrorMsg(null);
      startingRef.current = true;
      setStarting(true);
      try {
        const { run_id, started_at } = await api.startResearch(payload);
        setReport(null);
        setReportError(null);
        setTopic(clean);
        setShowMobileBar(false);
        setMobilePane("report");
        attachStream(run_id, clean, runOptions, parseEpochSecondsToMs(started_at) ?? Date.now());
        nav(runPath(run_id));
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Could not start research.");
      } finally {
        startingRef.current = false;
        setStarting(false);
      }
    },
    [topic, options, attachStream, nav]
  );

  // Load whatever run the URL points at (works after refresh and for shared links)
  const routeRunId = route.name === "run" ? route.runId : null;
  useEffect(() => {
    if (!routeRunId) return;
    if (liveRef.current?.runId === routeRunId || report?.run_id === routeRunId) {
      setReportLoading(false);
      setReportError(null);
      return;
    }
    let cancelled = false;
    setReportLoading(true);
    setReportError(null);
    (async () => {
      try {
        await loadReport(routeRunId, () => !cancelled);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 404) {
          try {
            const status = await api.researchStatus(routeRunId);
            if (cancelled) return;
            if (status.status === "running") {
              if (liveRef.current && (liveRef.current.phase === "running" || liveRef.current.phase === "cancelling")) {
                setReportError("A different research run is being tracked in this window. Open this progress link in another tab.");
                return;
              }
              setReport(null);
              attachStream(
                routeRunId,
                status.topic || "",
                options,
                parseEpochSecondsToMs(status.started_at)
              );
            } else if (status.status === "completed") {
              try {
                await loadReport(routeRunId, () => !cancelled);
              } catch (loadErr) {
                if (cancelled) return;
                const activeOther =
                  liveRef.current &&
                  (liveRef.current.phase === "running" || liveRef.current.phase === "cancelling");
                if (activeOther) {
                  setReportError(
                    loadErr instanceof Error ? loadErr.message : "Could not load the finished report."
                  );
                } else {
                  setLive({
                    runId: routeRunId,
                    topic: status.topic || "",
                    ...createInitialLiveProgress(parseEpochSecondsToMs(status.started_at)),
                    phase: "completed",
                    error:
                      loadErr instanceof Error ? loadErr.message : "Could not load the finished report.",
                    reconnecting: false,
                    options,
                  });
                }
              }
            } else {
              setReportError(
                status.status === "cancelled"
                  ? "This research was cancelled before it finished, so no report was saved. Provider requests already sent before stopping may still count toward usage."
                  : `This research failed before finishing${status.error ? `: ${status.error}` : "."}`
              );
            }
          } catch {
            if (!cancelled) setReportError("This report doesn't exist. It may have been deleted.");
          }
        } else {
          setReportError(err instanceof Error ? err.message : "Could not open this report.");
        }
      } finally {
        if (!cancelled) setReportLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [routeRunId, live?.runId, report?.run_id]);

  // Page title
  useEffect(() => {
    const base = "Evidentia";
    let title = `${base} | Source-Checked Research`;
    if (route.name === "history") title = `History · ${base}`;
    else if (route.name === "quality") title = `Quality checks · ${base}`;
    else if (route.name === "notfound") title = `Page not found · ${base}`;
    else if (route.name === "run") {
      const t = live?.runId === route.runId ? live.topic : report?.run_id === route.runId ? report.topic : "";
      if (t) title = `${live?.runId === route.runId && live.phase === "running" ? "Researching: " : ""}${t} · ${base}`;
    }
    document.title = title;
  }, [route, live?.runId, live?.topic, live?.phase, report?.run_id, report?.topic]);

  // "/" focuses the research box from anywhere (except when a modal dialog is open)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey) return;
      if (document.querySelector('[role="dialog"][aria-modal="true"]')) return;
      if (document.querySelector('[role="dialog"]:not([aria-hidden="true"]):not([hidden])')) return;
      const el = e.target as HTMLElement;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable)) return;
      e.preventDefault();
      if (route.name !== "home" && route.name !== "run") nav("/");
      if (route.name === "run") setShowMobileBar(true);
      requestAnimationFrame(() => inputRef.current?.focus());
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [route.name, nav]);

  // ---------- Actions ----------
  const handleLoadDemo = async () => {
    setErrorMsg(null);
    try {
      const res = await api.seedDemo();
      // Leave the active research stream connected while viewing the example.
      if (savedMapStateRef.current?.runId !== res.report.run_id) {
        savedMapStateRef.current = null;
      }
      setReport(res.report);
      setReportError(null);
      setTopic(res.report.topic);
      setSelection({ sourceId: null, claimId: null, focusNonce: 0 });
      setSideTab("sources");
      setMobilePane("report");
      nav(runPath(res.run_id));
      setHistoryRevision((v) => v + 1);
      refreshMetadata();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not open the example report.");
    }
  };

  const handleOpenSource = useCallback((sourceId: string, claimId?: string) => {
    selectionFocusNonceRef.current += 1;
    setSelection({ sourceId, claimId: claimId || null, focusNonce: selectionFocusNonceRef.current });
    savedMapStateRef.current = syncSavedMapSelection(
      savedMapStateRef.current,
      reportRef.current?.run_id ?? null,
      claimId
    );
    setSideTab("sources");
    if (!isDesktop()) {
      setMobilePane("sources");
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }, []);

  const handleSourceFocusHandled = useCallback(() => {
    setSelection((prev) => (prev.focusNonce ? { ...prev, focusNonce: 0 } : prev));
  }, []);

  const handleRetryReportLoad = useCallback(
    async (targetRunId: string) => {
      if (reloadingReportRef.current) return;
      reloadingReportRef.current = true;
      setReloadingReport(true);
      updateLive(targetRunId, (prev) =>
        prev.phase === "completed" ? { ...prev, error: null } : prev
      );
      try {
        await loadReport(targetRunId, () => isRunOnRoute(targetRunId));
        setLive((prev) => (prev?.runId === targetRunId ? null : prev));
        showToast("Report ready");
        refreshMetadata();
      } catch (err) {
        updateLive(targetRunId, (prev) =>
          prev.phase === "completed"
            ? {
                ...prev,
                error: err instanceof Error ? err.message : "Could not load the finished report.",
              }
            : prev
        );
      } finally {
        reloadingReportRef.current = false;
        setReloadingReport(false);
      }
    },
    [loadReport, refreshMetadata, showToast, updateLive]
  );

  const handleCancel = async () => {
    if (!live || isTerminalLivePhase(live.phase)) return;
    const targetRunId = live.runId;
    updateLive(targetRunId, (prev) => (isTerminalLivePhase(prev.phase) ? prev : { ...prev, phase: "cancelling" }));
    try {
      const res = await api.cancelResearch(targetRunId);
      if (res.status === "cancelled") {
        updateLive(targetRunId, (prev) =>
          isTerminalLivePhase(prev.phase) ? prev : { ...prev, phase: "cancelled", reconnecting: false }
        );
      }
    } catch (err) {
      updateLive(targetRunId, (prev) =>
        prev.phase === "cancelling" ? { ...prev, phase: "running" } : prev
      );
      setErrorMsg(err instanceof Error ? err.message : "Could not stop the research.");
    }
  };

  const handleDeleteRun = async (runId: string) => {
    try {
      await api.deleteRun(runId);
      setRuns((prev) => prev.filter((r) => r.run_id !== runId));
      if (report?.run_id === runId) setReport(null);
      showToast("Report deleted");
      refreshMetadata();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not delete the report.");
      throw err;
    }
  };

  const handleClearCache = async () => {
    try {
      const res = await api.clearCache();
      showToast(`Cleared ${res.deleted_search_entries} saved searches and ${res.deleted_page_entries} pages`);
      refreshMetadata();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not clear saved results.");
    }
  };

  // ---------- Quality checks (background job, survives navigation and refresh) ----------
  const [evalJobId, setEvalJobId] = useState<string | null>(() => {
    try {
      return sessionStorage.getItem(EVAL_JOB_KEY);
    } catch {
      return null;
    }
  });

  const setEvalJob = (id: string | null) => {
    setEvalJobId(id);
    try {
      if (id) sessionStorage.setItem(EVAL_JOB_KEY, id);
      else sessionStorage.removeItem(EVAL_JOB_KEY);
    } catch {
      // ignore
    }
  };

  const handleRunEval = async (limit: number) => {
    setErrorMsg(null);
    try {
      const { job_id } = await api.runEvals({ limit, depth: "quick", use_cache: options.useCache });
      setEvalJob(job_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not start quality checks.");
    }
  };

  useEffect(() => {
    if (!evalJobId) return;
    let stopped = false;
    let timer = 0;
    const poll = async () => {
      try {
        const job = await api.getEvalJob(evalJobId);
        if (stopped) return;
        if (job.status === "completed") {
          setEvalJob(null);
          showToast("Quality checks finished");
          refreshMetadata();
          return;
        }
        if (job.status === "failed") {
          setEvalJob(null);
          setErrorMsg(job.error || "Quality checks failed.");
          return;
        }
      } catch (err) {
        if (stopped) return;
        if (err instanceof ApiError && err.status === 404) {
          setEvalJob(null); // server restarted; the job is gone
          return;
        }
      }
      timer = window.setTimeout(poll, 3000);
    };
    timer = window.setTimeout(poll, 1500);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [evalJobId]);

  // ---------- Render helpers ----------
  const liveForRoute = live && routeRunId === live.runId ? live : null;
  const reportForRoute = report && routeRunId === report.run_id ? report : null;
  const canResearch = Boolean(health && health.configured_llm_providers.length > 0);
  const showRunningPill = live && (live.phase === "running" || live.phase === "cancelling") && routeRunId !== live.runId;

  const sideItems = [
    { id: "sources" as const, label: "Sources", count: reportForRoute?.sources.length },
    {
      id: "steps" as const,
      label: "Steps",
      count: (liveForRoute ? liveForRoute.steps : reportForRoute?.steps || []).length || undefined,
    },
    { id: "map" as const, label: "Map" },
  ];

  const savedMapState = resolvePerReportMapState(savedMapStateRef.current, reportForRoute?.run_id ?? null);

  const panel = (
    <>
      {sideTab === "sources" && (
        <SourceDrawer
          report={reportForRoute}
          selectedSourceId={selection.sourceId}
          selectedClaimId={selection.claimId}
          focusRequestKey={selection.focusNonce}
          onFocusHandled={handleSourceFocusHandled}
          onSelect={(sourceId, claimId) => {
            setSelection({ sourceId, claimId: claimId || null, focusNonce: 0 });
            savedMapStateRef.current = syncSavedMapSelection(
              savedMapStateRef.current,
              reportForRoute?.run_id ?? null,
              claimId
            );
            if (!sourceId) asideBodyRef.current?.scrollTo({ top: 0 });
          }}
        />
      )}
      {sideTab === "steps" && (
        <StepInspector
          steps={liveForRoute ? liveForRoute.steps : reportForRoute?.steps || []}
          liveMessage={liveForRoute && liveForRoute.phase === "running" ? liveForRoute.message : null}
        />
      )}
      {sideTab === "map" && (
        <EvidenceGraphView
          key={reportForRoute?.run_id ?? "empty"}
          report={reportForRoute}
          theme={theme}
          accent={accent}
          selectedClaimId={selection.claimId}
          initialFilter={savedMapState.filter}
          initialViewport={savedMapState.viewport}
          initialSelectedNodeId={savedMapState.selectedNodeId}
          onViewStateChange={(next) => {
            savedMapStateRef.current = next;
          }}
          onSelectSource={handleOpenSource}
        />
      )}
    </>
  );

  const renderWorkspace = () => {
    let main: ReactNode;
    let unavailable = false;
    if (liveForRoute) {
      main = (
        <RunProgress
          topic={liveForRoute.topic}
          stage={liveForRoute.stage}
          visitedStages={liveForRoute.visitedStages}
          message={liveForRoute.message}
          steps={liveForRoute.steps}
          conflicts={liveForRoute.conflicts}
          counters={liveForRoute.counters}
          startedAt={liveForRoute.startedAt}
          phase={liveForRoute.phase}
          error={liveForRoute.error}
          reconnecting={liveForRoute.reconnecting}
          retryingReport={reloadingReport}
          onCancel={handleCancel}
          onRetry={() => {
            if (getRetryActionForPhase(liveForRoute.phase) === "reload_report") {
              void handleRetryReportLoad(liveForRoute.runId);
            } else {
              void startResearch(liveForRoute.topic, liveForRoute.options);
            }
          }}
          onEdit={() => {
            setTopic(liveForRoute.topic);
            setLive(null);
            nav("/");
          }}
        />
      );
    } else if (reportForRoute) {
      main = (
        <ReportViewer
          key={reportForRoute.run_id}
          report={reportForRoute}
          selectedSourceId={selection.sourceId}
          onOpenSource={handleOpenSource}
          onToast={showToast}
          onRerun={(t, depth) => {
            setTopic(t);
            showToast("Researching again with fresh searches");
            startResearch(t, { depth: depth as Depth, useCache: false });
          }}
        />
      );
    } else if (reportError) {
      unavailable = true;
      main = (
        <EmptyState
          title="Report unavailable"
          action={
            <>
              <Button variant="primary" onClick={() => nav("/")}>
                New research
              </Button>
              <Button onClick={() => nav("/history")}>Open history</Button>
            </>
          }
        >
          {reportError}
        </EmptyState>
      );
    } else {
      main = (
        <div className="max-w-[72ch] space-y-4" aria-busy={reportLoading} aria-label="Loading report">
          <div className="h-9 w-3/4 rounded-lg skel-shimmer" />
          <div className="h-20 rounded-xl skel-shimmer" />
          <div className="h-40 rounded-xl skel-shimmer" />
        </div>
      );
    }

    return (
      <section key="workspace" className="anim-view">
        <div className="print-hidden border-b px-4 sm:px-5 py-3" style={{ background: "var(--bg)", borderColor: "var(--border)" }}>
          <div className="max-w-7xl mx-auto">
            <div className={showMobileBar ? "block" : "hidden md:block"}>
              <ResearchForm
                ref={inputRef}
                variant="compact"
                topic={topic}
                onTopicChange={setTopic}
                options={options}
                onOptionsChange={setOptions}
                onSubmit={() => startResearch()}
                busy={starting}
                depthBudgets={health?.depth_budgets}
                depthBudgetStatus={resolveDepthBudgetStatus(health, healthError)}
                disabledReason={canResearch ? null : "Add an API key to research"}
              />
            </div>
            {!showMobileBar && (
              <Button
                className="md:hidden w-full"
                icon={<Plus size={16} aria-hidden="true" />}
                onClick={() => {
                  setShowMobileBar(true);
                  requestAnimationFrame(() => inputRef.current?.focus());
                }}
              >
                New question
              </Button>
            )}
          </div>
        </div>

        {!unavailable && (
        <div
          className="print-hidden lg:hidden sticky z-20 px-4 py-2 border-b overflow-x-auto no-scrollbar"
          style={{ top: "var(--header-h)", background: "var(--surface)", borderColor: "var(--border)" }}
        >
          <Tabs
            idPrefix="mobile"
            label="Report views"
            value={mobilePane}
            onChange={(id) => {
              setMobilePane(id);
              if (id !== "report") setSideTab(id);
            }}
            items={[{ id: "report" as const, label: liveForRoute ? "Progress" : "Report" }, ...sideItems]}
          />
        </div>
        )}

        <div
          className={`print-full max-w-7xl mx-auto px-4 sm:px-5 py-6 grid grid-cols-1 gap-8 items-start ${
            unavailable ? "" : "lg:grid-cols-[minmax(0,1.75fr)_minmax(340px,1fr)]"
          }`}
        >
          <div
            id="mobile-panel-report"
            role="tabpanel"
            aria-labelledby="mobile-tab-report"
            className={unavailable || mobilePane === "report" ? "block min-w-0" : "hidden lg:block min-w-0"}
          >
            {main}
          </div>

          {!unavailable && (
          <aside
            aria-label="Supporting details"
            className={`min-w-0 print-hidden rounded-xl border lg:sticky lg:top-[calc(var(--header-h)+16px)] lg:max-h-[calc(100dvh-var(--header-h)-32px)] flex-col overflow-hidden ${
              mobilePane !== "report" ? "flex" : "hidden lg:flex"
            }`}
            style={{ background: "var(--surface)", borderColor: "var(--border)" }}
          >
            <div className="hidden lg:block p-2 border-b shrink-0" style={{ background: "var(--surface-2)", borderColor: "var(--border)" }}>
              <Tabs idPrefix="side" label="Supporting details" value={sideTab} onChange={setSideTab} items={sideItems} stretch />
            </div>
            <div
              ref={asideBodyRef}
              id={`side-panel-${sideTab}`}
              role="tabpanel"
              aria-labelledby={`side-tab-${sideTab}`}
              className="p-4 overflow-y-auto flex-1"
            >
              {panel}
            </div>
          </aside>
          )}
        </div>
      </section>
    );
  };

  return (
    <div className="min-h-[100dvh] flex flex-col" style={{ background: "var(--bg)", color: "var(--text)" }}>
      <a href="#main" className="skip-link print-hidden">
        Skip to content
      </a>

      <AppHeader
        route={route}
        historyCount={health?.saved_runs_count ?? runs.length}
        themePref={themePref}
        onThemePref={setThemePref}
        accent={accent}
        onAccent={setAccent}
        health={health}
        healthError={healthError}
        onClearCache={handleClearCache}
      />

      <div role="alert" aria-live="assertive" className={`print-hidden collapse-grid ${errorMsg ? "is-open" : ""}`}>
        <div className="overflow-hidden">
          {errorMsg && (
            <div className="border-b px-4 py-2.5 text-sm" style={{ background: "var(--danger-bg)", color: "var(--danger-text)", borderColor: "var(--danger-border)" }}>
              <div className="max-w-7xl mx-auto flex items-center justify-between gap-4">
                <span className="break-words">{errorMsg}</span>
                <button
                  type="button"
                  onClick={() => setErrorMsg(null)}
                  aria-label="Dismiss message"
                  className="shrink-0 w-9 h-9 inline-flex items-center justify-center rounded-lg btn-press"
                >
                  <X size={16} />
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      {showRunningPill && live && (
        <div className="print-hidden border-b px-4 py-2 text-sm" style={{ background: "var(--accent-soft)", borderColor: "var(--accent-border)", color: "var(--accent-soft-text)" }}>
          <div className="max-w-7xl mx-auto flex items-center gap-3">
            <Loader2 size={15} className="anim-spin shrink-0" aria-hidden="true" />
            <span className="min-w-0 truncate">
              Researching <strong>{live.topic}</strong>
            </span>
            <a {...linkProps(runPath(live.runId))} className="ml-auto inline-flex items-center gap-1 font-semibold shrink-0">
              View progress <ArrowRight size={14} aria-hidden="true" />
            </a>
          </div>
        </div>
      )}

      <main id="main" tabIndex={-1} className="flex-1 w-full outline-none">
        {route.name === "home" && (
          <HomeView
            inputRef={inputRef}
            health={health}
            healthError={healthError}
            topic={topic}
            onTopicChange={setTopic}
            options={options}
            onOptionsChange={setOptions}
            onSubmit={() => startResearch()}
            starting={starting}
            onLoadDemo={handleLoadDemo}
            recentRuns={runs}
          />
        )}
        {route.name === "run" && renderWorkspace()}
        {route.name === "history" && (
          <HistoryView
            fetchHistory={api.listHistory}
            onDelete={handleDeleteRun}
            onLoadDemo={handleLoadDemo}
            refreshToken={historyRevision}
          />
        )}
        {route.name === "quality" && (
          <EvalDashboard
            benchmarks={benchmarks}
            benchmarksLoading={benchmarksLoading}
            evalRuns={evalRuns}
            running={Boolean(evalJobId)}
            canRun={canResearch}
            onRunEval={handleRunEval}
          />
        )}
        {route.name === "notfound" && (
          <div className="max-w-xl mx-auto px-5 py-16">
            <EmptyState
              title="Page not found"
              action={
                <>
                  <Button variant="primary" onClick={() => nav("/")}>
                    Go to research
                  </Button>
                  <Button onClick={() => nav("/history")}>Open history</Button>
                </>
              }
            >
              This address doesn't match any page in Evidentia.
            </EmptyState>
          </div>
        )}
      </main>

      <footer className="print-hidden border-t px-5 py-3 text-xs" style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text-muted)" }}>
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-2">
          <span>
            {healthError
              ? "Server unreachable"
              : !health
              ? "Connecting…"
              : canResearch
              ? `Ready · ${health.configured_llm_providers.join(", ")}`
              : "Example mode · add an API key in .env to run live research"}
          </span>
          {health && <span>{health.cache_stats.total_calls_saved} API calls saved by reusing results</span>}
        </div>
      </footer>

      <div className="print-hidden fixed bottom-4 inset-x-0 z-50 flex justify-center pointer-events-none" aria-live="polite">
        {toast && (
          <div
            key={toast.id}
            className="toast pointer-events-auto rounded-lg px-4 py-2.5 text-sm font-medium shadow-lg"
            style={{ background: "var(--text)", color: "var(--bg)", boxShadow: "var(--shadow-pop)" }}
          >
            {toast.message}
          </div>
        )}
      </div>
    </div>
  );
}
