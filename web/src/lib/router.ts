import { useCallback, useEffect, useState, type MouseEvent } from "react";

/** Minimal History-API router: shareable URLs, working back/forward, and refresh-safe reports. */
export type Route =
  | { name: "home" }
  | { name: "run"; runId: string }
  | { name: "history" }
  | { name: "quality" }
  | { name: "notfound" };

const RUN_RE = /^\/runs\/([A-Za-z0-9_-]{3,64})\/?$/;

export function parseRoute(pathname: string): Route {
  const path = pathname.replace(/\/+$/, "") || "/";
  if (path === "/") return { name: "home" };
  if (path === "/history") return { name: "history" };
  if (path === "/quality") return { name: "quality" };
  const m = path.match(RUN_RE);
  if (m) return { name: "run", runId: m[1] };
  return { name: "notfound" };
}

export function runPath(runId: string): string {
  return `/runs/${encodeURIComponent(runId)}`;
}

const NAV_EVENT = "evidentia:navigate";

export function navigate(path: string, opts: { replace?: boolean } = {}): void {
  if (path === window.location.pathname) return;
  if (opts.replace) window.history.replaceState({}, "", path);
  else window.history.pushState({}, "", path);
  window.dispatchEvent(new Event(NAV_EVENT));
  window.scrollTo({ top: 0 });
}

export function useRoute(): [Route, typeof navigate] {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.pathname));

  useEffect(() => {
    const sync = () => setRoute(parseRoute(window.location.pathname));
    window.addEventListener("popstate", sync);
    window.addEventListener(NAV_EVENT, sync);
    return () => {
      window.removeEventListener("popstate", sync);
      window.removeEventListener(NAV_EVENT, sync);
    };
  }, []);

  const nav = useCallback(navigate, []);
  return [route, nav];
}

/** Props for <a> elements that navigate client-side while keeping real hrefs (open in new tab works). */
export function linkProps(path: string) {
  return {
    href: path,
    onClick: (e: MouseEvent<HTMLAnchorElement>) => {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      navigate(path);
    },
  };
}
