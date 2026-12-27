/** A delayed network response may only update the report it was requested for. */
export async function loadCurrentReport<T extends { run_id: string }>(
  runId: string,
  fetchReport: (id: string) => Promise<T>,
  isCurrent: () => boolean,
  commit: (report: T) => void
): Promise<T> {
  const report = await fetchReport(runId);
  if (report.run_id !== runId) throw new Error("The server returned a different report.");
  if (isCurrent()) commit(report);
  return report;
}

/** Invalidate asynchronous callbacks when replacing or closing a stream. */
export class StreamGeneration {
  private generation = 0;

  begin(): () => boolean {
    const generation = ++this.generation;
    return () => this.generation === generation;
  }

  invalidate(): void {
    this.generation += 1;
  }
}
