import {
  forwardRef,
  useRef,
  type ButtonHTMLAttributes,
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { Loader2 } from "lucide-react";
import type { Tone } from "../lib/evidence";

// ---------------------------------------------------------------------------
// Button
// ---------------------------------------------------------------------------

type ButtonVariant = "primary" | "secondary" | "ghost" | "danger";
type ButtonSize = "md" | "sm";

const VARIANT_STYLE: Record<ButtonVariant, CSSProperties> = {
  primary: { background: "var(--accent)", color: "var(--accent-fg)", borderColor: "var(--accent)" },
  secondary: { background: "var(--surface)", color: "var(--text)", borderColor: "var(--border-strong)" },
  ghost: { background: "transparent", color: "var(--text-muted)", borderColor: "transparent" },
  danger: { background: "var(--danger-bg)", color: "var(--danger-text)", borderColor: "var(--danger-border)" },
};

const SIZE_CLASS: Record<ButtonSize, string> = {
  md: "min-h-[44px] px-4 text-sm",
  sm: "min-h-[36px] px-3 text-[13px]",
};

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  icon?: ReactNode;
  loading?: boolean;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = "secondary", size = "md", icon, loading, className = "", style, children, disabled, type, ...rest },
  ref
) {
  return (
    <button
      ref={ref}
      type={type || "button"}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      className={`inline-flex items-center justify-center gap-2 rounded-lg border font-semibold whitespace-nowrap btn-press ${SIZE_CLASS[size]} ${className}`}
      style={{ ...VARIANT_STYLE[variant], ...style }}
      {...rest}
    >
      {loading ? <Loader2 size={16} className="anim-spin" aria-hidden="true" /> : icon}
      {children}
    </button>
  );
});

// ---------------------------------------------------------------------------
// Badge
// ---------------------------------------------------------------------------

export const TONE_STYLE: Record<Tone, CSSProperties> = {
  ok: { background: "var(--ok-bg)", color: "var(--ok-text)", borderColor: "var(--ok-border)" },
  caution: { background: "var(--caution-bg)", color: "var(--caution-text)", borderColor: "var(--caution-border)" },
  danger: { background: "var(--danger-bg)", color: "var(--danger-text)", borderColor: "var(--danger-border)" },
  neutral: { background: "var(--neutral-bg)", color: "var(--neutral-text)", borderColor: "var(--neutral-border)" },
  accent: { background: "var(--accent-soft)", color: "var(--accent-soft-text)", borderColor: "var(--accent-border)" },
};

export function Badge({
  tone = "neutral",
  children,
  icon,
  title,
  className = "",
}: {
  tone?: Tone;
  children: ReactNode;
  icon?: ReactNode;
  title?: string;
  className?: string;
}) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded-md border whitespace-nowrap ${className}`}
      style={TONE_STYLE[tone]}
    >
      {icon}
      {children}
    </span>
  );
}

// ---------------------------------------------------------------------------
// Tabs (WAI-ARIA tabs pattern: roving tabindex + arrow keys)
// ---------------------------------------------------------------------------

export interface TabItem<T extends string> {
  id: T;
  label: ReactNode;
  count?: number;
}

export function Tabs<T extends string>({
  items,
  value,
  onChange,
  label,
  idPrefix,
  className = "",
  stretch = false,
}: {
  items: TabItem<T>[];
  value: T;
  onChange: (id: T) => void;
  label: string;
  idPrefix: string;
  className?: string;
  stretch?: boolean;
}) {
  const refs = useRef<Array<HTMLButtonElement | null>>([]);

  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next = -1;
    if (e.key === "ArrowRight") next = (idx + 1) % items.length;
    else if (e.key === "ArrowLeft") next = (idx - 1 + items.length) % items.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = items.length - 1;
    if (next >= 0) {
      e.preventDefault();
      onChange(items[next].id);
      refs.current[next]?.focus();
    }
  };

  return (
    <div role="tablist" aria-label={label} className={`flex gap-1 ${className}`}>
      {items.map((item, idx) => {
        const selected = item.id === value;
        return (
          <button
            key={item.id}
            ref={(el) => {
              refs.current[idx] = el;
            }}
            type="button"
            role="tab"
            id={`${idPrefix}-tab-${item.id}`}
            aria-selected={selected}
            aria-controls={`${idPrefix}-panel-${item.id}`}
            tabIndex={selected ? 0 : -1}
            onClick={() => onChange(item.id)}
            onKeyDown={(e) => onKeyDown(e, idx)}
            className={`min-h-[40px] px-3.5 rounded-lg text-sm border whitespace-nowrap inline-flex items-center justify-center gap-1.5 transition-colors ${
              stretch ? "flex-1" : ""
            }`}
            style={
              selected
                ? {
                    background: "var(--accent-soft)",
                    color: "var(--accent-soft-text)",
                    borderColor: "var(--accent-border)",
                    fontWeight: 600,
                  }
                : { background: "transparent", color: "var(--text-muted)", borderColor: "transparent", fontWeight: 500 }
            }
          >
            {item.label}
            {typeof item.count === "number" && (
              <span
                className="text-[11px] tabular-nums px-1.5 rounded-full"
                style={{ background: selected ? "var(--surface)" : "var(--surface-2)" }}
              >
                {item.count}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Segmented radio group (used for depth / theme choices)
// ---------------------------------------------------------------------------

export function Segmented<T extends string>({
  name,
  options,
  value,
  onChange,
  label,
}: {
  name: string;
  options: Array<{ id: T; label: ReactNode; hint?: string }>;
  value: T;
  onChange: (id: T) => void;
  label: string;
}) {
  return (
    <fieldset className="min-w-0">
      <legend className="sr-only">{label}</legend>
      <div className="grid gap-1.5 p-1 rounded-xl border" style={{ gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))`, background: "var(--surface-2)", borderColor: "var(--border)" }}>
        {options.map((opt) => {
          const checked = opt.id === value;
          return (
            <label
              key={opt.id}
              className="relative rounded-lg px-2.5 py-1.5 text-center border transition-colors"
              style={
                checked
                  ? { background: "var(--surface)", borderColor: "var(--accent-border)", boxShadow: "var(--shadow-hover)" }
                  : { background: "transparent", borderColor: "transparent" }
              }
            >
              <input
                type="radio"
                name={name}
                value={opt.id}
                checked={checked}
                onChange={() => onChange(opt.id)}
                className="sr-only peer"
              />
              <span
                className="block text-sm font-semibold"
                style={{ color: checked ? "var(--text)" : "var(--text-muted)" }}
              >
                {opt.label}
              </span>
              {opt.hint && (
                <span className="block text-[11px] leading-tight mt-0.5" style={{ color: "var(--text-subtle)" }}>
                  {opt.hint}
                </span>
              )}
              <span className="pointer-events-none absolute inset-0 rounded-lg peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2" style={{ outlineColor: "var(--accent)" }} />
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}

// ---------------------------------------------------------------------------
// Misc
// ---------------------------------------------------------------------------

export function Card({
  children,
  className = "",
  style,
  as: Tag = "div",
}: {
  children: ReactNode;
  className?: string;
  style?: CSSProperties;
  as?: "div" | "section" | "article" | "aside";
}) {
  return (
    <Tag
      className={`rounded-xl border surface-morph ${className}`}
      style={{ background: "var(--surface)", borderColor: "var(--border)", ...style }}
    >
      {children}
    </Tag>
  );
}

export function EmptyState({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div
      className="rounded-xl border border-dashed p-8 text-center space-y-3 anim-panel"
      style={{ background: "var(--surface)", borderColor: "var(--border-strong)" }}
    >
      <p className="text-base font-semibold">{title}</p>
      {children && (
        <div className="text-sm max-w-md mx-auto" style={{ color: "var(--text-muted)" }}>
          {children}
        </div>
      )}
      {action && <div className="pt-1 flex justify-center gap-2 flex-wrap">{action}</div>}
    </div>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd
      className="inline-flex items-center justify-center min-w-[20px] h-5 px-1 rounded border text-[11px] font-mono"
      style={{ background: "var(--surface-2)", borderColor: "var(--border-strong)", color: "var(--text-muted)" }}
    >
      {children}
    </kbd>
  );
}
