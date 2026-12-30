/**
 * Pure report-local UI state helpers for `ReportViewer`.
 * Ensures opened section-source disclosures stay scoped to a single `runId`
 * and reset cleanly whenever the active report changes.
 */

export interface ReportSectionDisclosureState {
  runId: string;
  openSections: Record<string, boolean>;
}

export function createReportSectionDisclosureState(runId: string): ReportSectionDisclosureState {
  return { runId, openSections: {} };
}

/** Return the active report's open-section map, resetting to `{}` if `runId` changed. */
export function resolveReportOpenSections(
  state: ReportSectionDisclosureState,
  runId: string
): Record<string, boolean> {
  return state.runId === runId ? state.openSections : {};
}

/** Toggle one section's source drawer on `runId`, resetting prior report state if `runId` changed. */
export function toggleReportSectionDisclosure(
  state: ReportSectionDisclosureState,
  runId: string,
  sectionId: string
): ReportSectionDisclosureState {
  const current = resolveReportOpenSections(state, runId);
  return {
    runId,
    openSections: {
      ...current,
      [sectionId]: !current[sectionId],
    },
  };
}
