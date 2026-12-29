/**
 * Lightweight, dependency-free accessibility helpers for modal dialogs:
 * - Focusable discovery and Tab / Shift+Tab focus trapping
 * - Reversible background inertness (`inert` + `aria-hidden`) and scroll locking
 * - Safe focus restoration back to connected trigger elements
 */

export const MODAL_FOCUSABLE_SELECTOR = [
  "a[href]",
  "button:not([disabled])",
  "input:not([disabled])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  '[tabindex]:not([tabindex="-1"])',
  '[contenteditable="true"]',
].join(", ");

export interface FocusableElementLike {
  focus: () => void;
  hasAttribute?: (name: string) => boolean;
  getAttribute?: (name: string) => string | null;
  hidden?: boolean;
  isConnected?: boolean;
  tabIndex?: number;
}

export interface TabKeyEventLike {
  key: string;
  shiftKey?: boolean;
  preventDefault: () => void;
}

export interface ModalContainerLike {
  querySelectorAll(selector: string): ArrayLike<FocusableElementLike>;
  contains?(node: Node | null): boolean;
  focus?(): void;
}

export function isElementFocusable(el: FocusableElementLike | null | undefined): boolean {
  if (!el || typeof el.focus !== "function") return false;
  if (el.hidden) return false;
  if (el.hasAttribute?.("disabled")) return false;
  if (el.getAttribute?.("aria-hidden") === "true") return false;
  if (typeof el.tabIndex === "number" && el.tabIndex < 0) return false;
  if (typeof getComputedStyle === "function" && typeof Element !== "undefined" && el instanceof Element) {
    const styles = getComputedStyle(el);
    if (styles.display === "none" || styles.visibility === "hidden") return false;
  }
  return true;
}

export function getFocusableElements(container: ModalContainerLike | null | undefined): FocusableElementLike[] {
  if (!container || typeof container.querySelectorAll !== "function") return [];
  return Array.from(container.querySelectorAll(MODAL_FOCUSABLE_SELECTOR)).filter(isElementFocusable);
}

/**
 * Trap Tab / Shift+Tab strictly inside `container`.
 * Returns `true` when this helper handled the keydown event (calling `preventDefault()`).
 */
export function handleModalTabKey(
  event: TabKeyEventLike,
  container: ModalContainerLike | null | undefined,
  activeElement: unknown
): boolean {
  if (event.key !== "Tab" || !container) return false;
  const focusables = getFocusableElements(container);
  if (focusables.length === 0) {
    event.preventDefault();
    container.focus?.();
    return true;
  }

  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  const inside = container.contains
    ? Boolean(activeElement && container.contains(activeElement as Node))
    : focusables.includes(activeElement as FocusableElementLike);

  if (!inside) {
    event.preventDefault();
    (event.shiftKey ? last : first).focus();
    return true;
  }

  if (event.shiftKey && activeElement === first) {
    event.preventDefault();
    last.focus();
    return true;
  }

  if (!event.shiftKey && activeElement === last) {
    event.preventDefault();
    first.focus();
    return true;
  }

  return false;
}

const NON_INTERACTIVE_BODY_TAGS = new Set(["SCRIPT", "STYLE", "LINK", "TEMPLATE", "NOSCRIPT"]);

interface InertSiblingSnapshot {
  element: HTMLElement;
  prevAriaHidden: string | null;
  prevInert: boolean;
  hadInertProp: boolean;
}

/**
 * Lock page scrolling and mark every sibling of `dialogHost` under `doc.body` as inert and
 * `aria-hidden="true"` so pointer, keyboard, and screen-reader interaction cannot escape behind
 * the modal. Returns an idempotent cleanup function restoring exact prior attributes and styles.
 */
export function lockBackgroundForModal(dialogHost: Element, doc: Document): () => void {
  const body = doc.body;
  const rootEl = doc.documentElement;
  if (!body) return () => {};

  const prevBodyOverflow = body.style.overflow;
  const prevBodyOverscroll = body.style.overscrollBehavior;
  const prevRootOverflow = rootEl ? rootEl.style.overflow : "";

  body.style.overflow = "hidden";
  body.style.overscrollBehavior = "contain";
  if (rootEl) {
    rootEl.style.overflow = "hidden";
  }

  const snapshots: InertSiblingSnapshot[] = [];
  for (const child of Array.from(body.children)) {
    if (child === dialogHost) continue;
    const tag = child.tagName ? child.tagName.toUpperCase() : "";
    if (NON_INTERACTIVE_BODY_TAGS.has(tag)) continue;

    const htmlChild = child as HTMLElement;
    const prevAriaHidden = htmlChild.getAttribute("aria-hidden");
    const hadInertProp = "inert" in htmlChild;
    const prevInert = hadInertProp ? Boolean(htmlChild.inert) : false;

    htmlChild.setAttribute("aria-hidden", "true");
    if (hadInertProp) {
      try {
        htmlChild.inert = true;
      } catch {
        // ignore read-only stubs
      }
    }

    snapshots.push({ element: htmlChild, prevAriaHidden, prevInert, hadInertProp });
  }

  let released = false;
  return () => {
    if (released) return;
    released = true;

    body.style.overflow = prevBodyOverflow;
    body.style.overscrollBehavior = prevBodyOverscroll;
    if (rootEl) {
      rootEl.style.overflow = prevRootOverflow;
    }

    for (const snap of snapshots) {
      if (snap.prevAriaHidden === null) {
        snap.element.removeAttribute("aria-hidden");
      } else {
        snap.element.setAttribute("aria-hidden", snap.prevAriaHidden);
      }
      if (snap.hadInertProp) {
        try {
          snap.element.inert = snap.prevInert;
        } catch {
          // ignore read-only stubs
        }
      }
    }
  };
}

/** Restore focus to a trigger element only if it is still connected in the DOM. */
export function restoreFocusIfConnected(target: FocusableElementLike | null | undefined): boolean {
  if (!target || typeof target.focus !== "function") return false;
  if (target.isConnected === false) return false;
  target.focus();
  return true;
}
