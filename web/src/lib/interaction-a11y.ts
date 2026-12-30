/**
 * Pure keyboard and screen-reader interaction helpers for report receipts and settings dialogs.
 * Kept dependency-free so every branch is directly testable offline in Node without a browser.
 */

import {
  getFocusableElements,
  handleModalTabKey,
  restoreFocusIfConnected,
  type FocusableElementLike,
  type ModalContainerLike,
} from "./modal-a11y.ts";

export interface ReceiptKeyEventLike {
  key: string;
  repeat?: boolean;
  altKey?: boolean;
  ctrlKey?: boolean;
  metaKey?: boolean;
  preventDefault: () => void;
}

export interface DialogKeyEventLike {
  key: string;
  shiftKey?: boolean;
  preventDefault: () => void;
  stopPropagation?: () => void;
}

export interface ReceiptClaimSummary {
  statement?: string | null;
}

function compactText(value: string | null | undefined, maxLen: number): string {
  const normalized = (value || "").replace(/\s+/g, " ").trim();
  if (!normalized) return "";
  if (normalized.length <= maxLen) return normalized;
  return `${normalized.slice(0, Math.max(1, maxLen - 1)).trimEnd()}…`;
}

/** True when a key should activate an inline receipt highlight button (Enter or Space). */
export function isReceiptActivationKey(key: string): boolean {
  return key === "Enter" || key === " " || key === "Spacebar";
}

/**
 * Toggle claim selection so activating an already-selected receipt deselects it,
 * matching the accessible claim list buttons and WAI-ARIA `aria-pressed` semantics.
 */
export function nextReceiptSelection(currentClaimId: string | null, targetClaimId: string): string | null {
  return currentClaimId === targetClaimId ? null : targetClaimId;
}

/**
 * Handle keyboard activation on a receipt `<mark role="button">` element.
 * Calls `preventDefault()` (preventing Space page scroll) and runs the same callback as pointer click.
 */
export function handleReceiptHighlightKeyDown(
  event: ReceiptKeyEventLike,
  claimId: string,
  onSelectClaim: (claimId: string) => void
): boolean {
  if (event.altKey || event.ctrlKey || event.metaKey) return false;
  if (!isReceiptActivationKey(event.key)) return false;
  event.preventDefault();
  if (!event.repeat) {
    onSelectClaim(claimId);
  }
  return true;
}

/**
 * Build a concise, meaningful accessible name for a highlighted source passage so screen-reader
 * users know whether the quote is verified or unverified and which key point it links to.
 */
export function buildReceiptHighlightLabel(
  quoteText: string,
  claim: ReceiptClaimSummary | undefined,
  verified: boolean
): string {
  const status = verified ? "Verified quote" : "Unverified passage";
  const quotePreview = compactText(quoteText, 100);
  const statementPreview = compactText(claim?.statement, 120);

  if (quotePreview && statementPreview) {
    return `${status}: "${quotePreview}". Key point: ${statementPreview}`;
  }
  if (quotePreview) {
    return `${status}: "${quotePreview}"`;
  }
  if (statementPreview) {
    return `${status}. Key point: ${statementPreview}`;
  }
  return status;
}

/**
 * Focus the primary entry point of an opened popover dialog (explicit close control when present,
 * otherwise first focusable descendant, otherwise the dialog container itself).
 */
export function focusOpenedDialog(
  container: ModalContainerLike | null | undefined,
  preferredTarget?: FocusableElementLike | null
): boolean {
  if (preferredTarget && typeof preferredTarget.focus === "function") {
    preferredTarget.focus();
    return true;
  }
  const first = getFocusableElements(container)[0];
  if (first) {
    first.focus();
    return true;
  }
  if (container && typeof container.focus === "function") {
    container.focus();
    return true;
  }
  return false;
}

/**
 * Handle Escape (dismiss + focus restoration trigger) and Tab / Shift+Tab trapping inside an open
 * settings or citation dialog. Returns "closed", "trapped", or "ignored".
 */
export function handlePopoverDialogKeyDown(
  event: DialogKeyEventLike,
  container: ModalContainerLike | null | undefined,
  activeElement: unknown,
  onEscapeClose: () => void
): "closed" | "trapped" | "ignored" {
  if (event.key === "Escape") {
    event.preventDefault();
    event.stopPropagation?.();
    onEscapeClose();
    return "closed";
  }
  if (event.key === "Tab" && handleModalTabKey(event, container, activeElement)) {
    return "trapped";
  }
  return "ignored";
}

/**
 * Decide whether a pointer interaction occurred outside both the dialog and its trigger button.
 */
export function isOutsidePopoverTarget(
  target: Node | null,
  dialog: { contains(node: Node | null): boolean } | null | undefined,
  trigger: { contains(node: Node | null): boolean } | null | undefined
): boolean {
  if (!target) return false;
  if (dialog?.contains(target)) return false;
  if (trigger?.contains(target)) return false;
  return true;
}

/** Restore focus back to a dialog trigger button only when still connected in the DOM. */
export function restoreDialogTriggerFocus(trigger: FocusableElementLike | null | undefined): boolean {
  return restoreFocusIfConnected(trigger);
}

export interface ScrollableFocusableLike extends FocusableElementLike {
  scrollIntoView?: (options?: ScrollIntoViewOptions) => void;
}

export interface SelectorContainerLike {
  querySelector(selector: string): ScrollableFocusableLike | null;
}

export type SourceFocusTargetKind = "receipt" | "claim" | "heading" | "fallback" | "none";

function escapeAttrValue(value: string): string {
  if (typeof CSS !== "undefined" && typeof CSS.escape === "function") {
    return CSS.escape(value);
  }
  return value.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
}

function focusElementSafely(target: ScrollableFocusableLike | null | undefined, scrollBlock?: ScrollLogicalPosition): boolean {
  if (!target || typeof target.focus !== "function") return false;
  if (target.isConnected === false) return false;
  if (scrollBlock && typeof target.scrollIntoView === "function") {
    target.scrollIntoView({ behavior: "smooth", block: scrollBlock });
  }
  try {
    (target.focus as (options?: FocusOptions) => void)({ preventScroll: Boolean(scrollBlock) });
  } catch {
    target.focus();
  }
  return true;
}

/**
 * Move keyboard focus explicitly into the opened source reader after navigating from a citation
 * ("Read in source"), conflict card, or Evidence Map node. Prioritizes the highlighted receipt,
 * then the matching claim button, then the source heading, then a fallback control.
 */
export function focusSourceReceiptTarget(options: {
  textContainer?: SelectorContainerLike | null;
  claimListContainer?: SelectorContainerLike | null;
  heading?: ScrollableFocusableLike | null;
  fallbackControl?: ScrollableFocusableLike | null;
  claimId?: string | null;
}): SourceFocusTargetKind {
  const escapedId = options.claimId ? escapeAttrValue(options.claimId) : null;

  if (escapedId && options.textContainer) {
    const receipt = options.textContainer.querySelector(`mark[data-claim-id="${escapedId}"]`);
    if (focusElementSafely(receipt, "center")) return "receipt";
  }

  if (escapedId && options.claimListContainer) {
    const claimBtn = options.claimListContainer.querySelector(`button[data-claim-id="${escapedId}"]`);
    if (focusElementSafely(claimBtn, "nearest")) return "claim";
  }

  if (focusElementSafely(options.heading, "nearest")) return "heading";
  if (focusElementSafely(options.fallbackControl, "nearest")) return "fallback";
  return "none";
}
