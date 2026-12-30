import { useMemo, useRef } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { prepareCitedMarkdown } from "../lib/evidence";
import { isSameUrlText, safeHttpUrl } from "../lib/labels";
import type { ResearchReport } from "../types";
import { CitationChip } from "./CitationChip";

export const EMPTY_CLAIM_IDS: string[] = [];

interface CitedMarkdownProps {
  text: string;
  report: ResearchReport;
  /** Unique per block so citation keys never collide across sections. */
  blockKey: string;
  sectionClaimIds?: string[];
  onOpenSource: (sourceId: string, claimId?: string) => void;
}

/** Renders LLM-written Markdown safely (no raw HTML) with interactive source citations. */
export function CitedMarkdown({
  text,
  report,
  blockKey,
  sectionClaimIds = EMPTY_CLAIM_IDS,
  onOpenSource,
}: CitedMarkdownProps) {
  const { markdown, refs } = useMemo(() => {
    const valid = new Set(report.sources.map((s) => s.source_id));
    return prepareCitedMarkdown(text, valid, blockKey);
  }, [text, report.sources, blockKey]);

  // Keep component function identities stable across parent rerenders (e.g. async metadata updates)
  // so open CitationChip dialogs never unmount and lose state or focus.
  const latestRef = useRef({ refs, report, sectionClaimIds, onOpenSource });
  latestRef.current = { refs, report, sectionClaimIds, onOpenSource };

  const components = useMemo<Components>(
    () => ({
      a: ({ href, children }) => {
        const current = latestRef.current;
        if (href && href.startsWith("#cite-")) {
          const ref = current.refs.get(href.slice("#cite-".length));
          if (ref) {
            return (
              <CitationChip
                report={current.report}
                citation={ref}
                sectionClaimIds={current.sectionClaimIds}
                onOpenSource={current.onOpenSource}
              />
            );
          }
        }
        const safe = href ? safeHttpUrl(href) : null;
        if (!safe) return <span>{children}</span>;
        const textLabel =
          typeof children === "string"
            ? children
            : Array.isArray(children) && children.length === 1 && typeof children[0] === "string"
            ? children[0]
            : "";
        const linkClass = textLabel && isSameUrlText(textLabel, safe, href) ? "prose-link no-print-url" : "prose-link";
        return (
          <a href={safe} target="_blank" rel="noopener noreferrer" className={linkClass}>
            {children}
          </a>
        );
      },
      // Report sections already have headings; demote any headings inside the prose
      h1: ({ children }) => <h3>{children}</h3>,
      h2: ({ children }) => <h3>{children}</h3>,
      pre: ({ children }) => (
        <pre tabIndex={0} aria-label="Code block">
          {children}
        </pre>
      ),
      table: ({ children }) => (
        <div className="prose-table-wrap" role="region" aria-label="Scrollable table" tabIndex={0}>
          <table>{children}</table>
        </div>
      ),
      img: () => null,
    }),
    []
  );

  return (
    <div className="prose-report">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {markdown}
      </ReactMarkdown>
    </div>
  );
}
