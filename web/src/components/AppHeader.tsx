import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Monitor, Moon, Settings2, Sun, X } from "lucide-react";
import {
  focusOpenedDialog,
  handlePopoverDialogKeyDown,
  isOutsidePopoverTarget,
  restoreDialogTriggerFocus,
} from "../lib/interaction-a11y";
import { ACCENT_OPTIONS, type AccentColor, type ThemePreference } from "../lib/labels";
import { linkProps, type Route } from "../lib/router";
import type { HealthStatus } from "../types";
import { Badge, Button } from "./ui";

interface AppHeaderProps {
  route: Route;
  historyCount: number;
  themePref: ThemePreference;
  onThemePref: (t: ThemePreference) => void;
  accent: AccentColor;
  onAccent: (a: AccentColor) => void;
  health: HealthStatus | null;
  healthError: boolean;
  onClearCache: () => Promise<void>;
}

const THEME_OPTIONS: Array<{ id: ThemePreference; label: string; icon: ReactNode }> = [
  { id: "light", label: "Light", icon: <Sun size={15} aria-hidden="true" /> },
  { id: "dark", label: "Dark", icon: <Moon size={15} aria-hidden="true" /> },
  { id: "system", label: "System", icon: <Monitor size={15} aria-hidden="true" /> },
];

function SettingsMenu({
  themePref,
  onThemePref,
  accent,
  onAccent,
  health,
  healthError,
  onClearCache,
}: Omit<AppHeaderProps, "route" | "historyCount">) {
  const [open, setOpen] = useState(false);
  const [clearing, setClearing] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const restoreFocusOnCloseRef = useRef(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const closeMenu = useCallback((restoreFocus: boolean) => {
    restoreFocusOnCloseRef.current = restoreFocus;
    setOpen(false);
  }, []);

  useEffect(() => {
    if (!open) {
      if (restoreFocusOnCloseRef.current) {
        restoreFocusOnCloseRef.current = false;
        restoreDialogTriggerFocus(btnRef.current);
      }
      return;
    }

    focusOpenedDialog(menuRef.current, closeBtnRef.current);

    const onDocPointer = (e: MouseEvent | TouchEvent) => {
      if (isOutsidePopoverTarget(e.target as Node | null, menuRef.current, btnRef.current)) {
        closeMenu(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      handlePopoverDialogKeyDown(e, menuRef.current, document.activeElement, () => closeMenu(true));
    };

    document.addEventListener("mousedown", onDocPointer);
    document.addEventListener("touchstart", onDocPointer);
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("mousedown", onDocPointer);
      document.removeEventListener("touchstart", onDocPointer);
      document.removeEventListener("keydown", onKeyDown, true);
    };
  }, [open, closeMenu]);

  const providers = health?.configured_llm_providers || [];
  const statusTone = healthError ? "danger" : providers.length ? "ok" : "caution";

  return (
    <div className="relative">
      <button
        ref={btnRef}
        type="button"
        onClick={() => (open ? closeMenu(true) : setOpen(true))}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-controls={open ? "settings-menu" : undefined}
        aria-label="Settings"
        className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg border inline-flex items-center justify-center gap-2 text-sm font-medium btn-press relative"
        style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text-muted)" }}
      >
        <Settings2 size={18} aria-hidden="true" />
        <span className="hidden md:inline">Settings</span>
        <span
          className="absolute top-1.5 right-1.5 md:static w-2 h-2 rounded-full"
          style={{ background: `var(--${statusTone}-text)` }}
          aria-hidden="true"
        />
      </button>

      {open && (
        <div
          ref={menuRef}
          id="settings-menu"
          role="dialog"
          aria-labelledby="settings-menu-title"
          tabIndex={-1}
          className="settings-popover surface-morph absolute right-0 mt-2 w-[min(320px,calc(100vw-24px))] rounded-xl border p-4 z-50 space-y-4"
          style={{ background: "var(--surface)", borderColor: "var(--border-strong)", boxShadow: "var(--shadow-pop)" }}
        >
          <div className="flex items-center justify-between gap-2">
            <h2 id="settings-menu-title" className="text-sm font-semibold">
              Settings
            </h2>
            <button
              ref={closeBtnRef}
              type="button"
              onClick={() => closeMenu(true)}
              aria-label="Close settings"
              className="w-8 h-8 -mr-1 inline-flex items-center justify-center rounded-lg btn-press"
              style={{ color: "var(--text-muted)" }}
            >
              <X size={16} aria-hidden="true" />
            </button>
          </div>

          <section className="space-y-2">
            <h3 className="text-xs font-semibold" style={{ color: "var(--text-muted)" }}>
              Status
            </h3>
            {healthError ? (
              <Badge tone="danger">Server unreachable</Badge>
            ) : health ? (
              <div className="space-y-1.5 text-xs" style={{ color: "var(--text-muted)" }}>
                <p className="flex items-center gap-2 flex-wrap">
                  <Badge tone={statusTone}>{providers.length ? "Ready" : "Example mode"}</Badge>
                  {providers.length ? `AI: ${providers.join(", ")}` : "Add an API key in .env to run live research"}
                </p>
                <p>Web search: {health.tavily_enabled ? "Tavily" : "DuckDuckGo"} + Wikipedia, arXiv, Hacker News</p>
                <p>PDF reading: {health.pdf_support ? "on" : "off (pip install pypdf)"}</p>
              </div>
            ) : (
              <p className="text-xs" style={{ color: "var(--text-muted)" }}>Checking…</p>
            )}
          </section>

          <section className="pt-4 border-t space-y-2" style={{ borderColor: "var(--border)" }}>
            <h3 className="text-xs font-semibold" style={{ color: "var(--text-muted)" }}>
              Appearance
            </h3>
            <div className="grid grid-cols-3 gap-1.5" role="group" aria-label="Theme">
              {THEME_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={themePref === opt.id}
                  onClick={() => onThemePref(opt.id)}
                  className="min-h-[40px] rounded-lg border text-xs font-medium inline-flex items-center justify-center gap-1.5 btn-press"
                  style={
                    themePref === opt.id
                      ? { background: "var(--accent-soft)", color: "var(--accent-soft-text)", borderColor: "var(--accent)" }
                      : { background: "var(--bg)", color: "var(--text)", borderColor: "var(--border)" }
                  }
                >
                  {opt.icon}
                  {opt.label}
                </button>
              ))}
            </div>
            <div className="flex gap-2 pt-1" role="group" aria-label="Accent colour">
              {ACCENT_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={accent === opt.id}
                  aria-label={`${opt.label} accent`}
                  title={opt.label}
                  onClick={() => onAccent(opt.id)}
                  className="w-9 h-9 rounded-full border-2 inline-flex items-center justify-center btn-press"
                  style={{ borderColor: accent === opt.id ? "var(--text)" : "transparent" }}
                >
                  <span className="w-6 h-6 rounded-full border border-black/15" style={{ background: opt.swatch }} aria-hidden="true" />
                </button>
              ))}
            </div>
          </section>

          {health && (
            <section className="pt-4 border-t space-y-2" style={{ borderColor: "var(--border)" }}>
              <h3 className="text-xs font-semibold" style={{ color: "var(--text-muted)" }}>
                Saved results
              </h3>
              <p className="text-xs" style={{ color: "var(--text-muted)" }}>
                {health.cache_stats.search_entries} searches and {health.cache_stats.page_entries} pages saved for{" "}
                {health.cache_stats.ttl_hours} h · {health.cache_stats.total_calls_saved} API calls avoided so far.
              </p>
              <Button
                size="sm"
                loading={clearing}
                onClick={async () => {
                  setClearing(true);
                  try {
                    await onClearCache();
                  } finally {
                    if (mountedRef.current) setClearing(false);
                  }
                }}
              >
                Clear saved results
              </Button>
            </section>
          )}
        </div>
      )}
    </div>
  );
}

export function AppHeader(props: AppHeaderProps) {
  const { route, historyCount } = props;
  const nav: Array<{ path: string; label: string; active: boolean; count?: number }> = [
    { path: "/", label: "Research", active: route.name === "home" || route.name === "run" },
    { path: "/history", label: "History", active: route.name === "history", count: historyCount },
    { path: "/quality", label: "Quality", active: route.name === "quality" },
  ];

  return (
    <header
      className="print-hidden sticky top-0 z-30 border-b surface-morph"
      style={{ background: "color-mix(in srgb, var(--surface) 97%, transparent)", borderColor: "var(--border)", backdropFilter: "saturate(1.4) blur(8px)" }}
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-5 h-[var(--header-h)] flex items-center justify-between gap-3">
        <a {...linkProps("/")} className="inline-flex items-center gap-2 text-lg font-bold tracking-tight shrink-0" style={{ color: "var(--text)" }}>
          <span className="w-6 h-6 rounded-md inline-flex items-center justify-center" style={{ background: "var(--accent)" }} aria-hidden="true">
            <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
              <path d="M3.5 8.5l3 3 6-7" stroke="var(--accent-fg)" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
          {/* Narrow phones need the room for the nav; keep the name for screen readers. */}
          <span className="sr-only sm:not-sr-only">Evidentia</span>
        </a>

        <nav aria-label="Main" className="flex items-center gap-0.5 sm:gap-1 min-w-0 overflow-x-auto no-scrollbar">
          {nav.map((item) => (
            <a
              key={item.path}
              {...linkProps(item.path)}
              aria-current={item.active ? "page" : undefined}
              className="min-h-[40px] px-2.5 sm:px-3.5 rounded-lg text-sm inline-flex items-center gap-1.5 whitespace-nowrap btn-press"
              style={
                item.active
                  ? { background: "var(--accent-soft)", color: "var(--accent-soft-text)", fontWeight: 600 }
                  : { color: "var(--text-muted)", fontWeight: 500 }
              }
            >
              {item.label}
              {typeof item.count === "number" && item.count > 0 && (
                <span className="text-[11px] tabular-nums px-1.5 rounded-full" style={{ background: item.active ? "var(--surface)" : "var(--surface-2)" }}>
                  {item.count}
                </span>
              )}
            </a>
          ))}
        </nav>

        <SettingsMenu {...props} />
      </div>
    </header>
  );
}
