export type AuthorityTier =
  | "primary_academic"
  | "official_primary"
  | "established_media"
  | "general_web"
  | "community_opinion";

export type EdgeRelation = "supports" | "contradicts" | "supersedes" | "nuances";

export type ConflictType =
  | "temporal_shift"
  | "methodology_diff"
  | "source_quality_gap"
  | "unresolved_debate";

export type DateProvenance = "published" | "modified" | "created" | "unknown";

export interface SourceDocument {
  source_id: string;
  url: string;
  title: string;
  domain: string;
  provider: string;
  authority_tier: AuthorityTier;
  published_date: string | null;
  date_provenance?: DateProvenance | null;
  excerpt: string;
  full_text: string;
  from_cache: boolean;
  word_count: number;
  content_kind?: "full_page" | "intro_extract" | "search_snippet" | null;
  excerpt_kind?: "intro_extract" | "search_snippet" | null;
}

export interface AtomicClaim {
  claim_id: string;
  source_id: string;
  statement: string;
  verbatim_quote: string;
  quote_verified: boolean;
  published_date: string | null;
  date_provenance?: DateProvenance | null;
  topic_cluster: string;
  authority_tier: AuthorityTier;
  confidence: number;
  /** Why a claim could not be verified (empty or missing when verified). */
  verification_note?: string;
  /** Which saved source text verified this receipt ("full_text" | "excerpt" | "none"); absent on legacy reports. */
  receipt_source?: "full_text" | "excerpt" | "none" | null;
}

export interface EvidenceEdge {
  edge_id: string;
  source_claim_id: string;
  target_claim_id: string;
  relation: EdgeRelation;
  rationale: string;
}

export interface ConflictDossier {
  conflict_id: string;
  topic: string;
  claim_a_ids: string[];
  claim_b_ids: string[];
  side_a_summary: string;
  side_b_summary: string;
  conflict_type: ConflictType;
  explanation: string;
  resolution_verdict: string | null;
  tie_breaker_query: string | null;
  resolved: boolean;
}

export interface EvidenceGraph {
  claims: AtomicClaim[];
  edges: EvidenceEdge[];
  conflicts: ConflictDossier[];
  clusters: string[];
}

export interface ReportSection {
  section_id: string;
  heading: string;
  content_markdown: string;
  source_ids: string[];
  claim_ids: string[];
  consensus_score: number;
  contested: boolean;
}

export interface ResearchStep {
  step_index: number;
  timestamp: string;
  stage: string;
  action: string;
  input_summary: string;
  output_summary: string;
  provider: string;
  cache_hit: boolean;
  duration_ms: number;
  metadata: Record<string, unknown>;
}

export interface RunMetrics {
  total_duration_ms: number;
  llm_calls: number;
  total_input_tokens: number;
  total_output_tokens: number;
  search_queries_total: number;
  search_cache_hits: number;
  page_cache_hits: number;
  sources_collected: number;
  claims_extracted: number;
  claims_quote_verified: number;
  conflicts_detected: number;
  providers_used: string[];
}

export interface ResearchReport {
  run_id: string;
  topic: string;
  depth: string;
  created_at: string;
  executive_summary: string;
  overall_consensus: number;
  sections: ReportSection[];
  sources: SourceDocument[];
  evidence_graph: EvidenceGraph;
  steps: ResearchStep[];
  metrics: RunMetrics;
  markdown: string;
  is_demo_fixture?: boolean;
  fixture_version?: string | null;
  fixture_as_of_date?: string | null;
  fixture_notice?: string | null;
}

export interface RunSummary {
  run_id: string;
  topic: string;
  depth: string;
  created_at: string;
  overall_consensus: number;
  sources_count: number;
  conflicts_count: number;
}

export interface RunHistoryPage {
  items: RunSummary[];
  next_cursor: string | null;
  has_more: boolean;
  total_count: number;
  matching_count: number;
  limit: number;
  query: string;
}

export interface RunHistoryPage {
  items: RunSummary[];
  next_cursor: string | null;
  has_more: boolean;
  total_count: number;
  matching_count: number;
  limit: number;
  query: string;
}

export interface ProgressCounters {
  searches: number;
  sources: number;
  claims: number;
  conflicts: number;
}

export interface ProgressEvent {
  run_id: string;
  event_type: string;
  stage: string;
  message: string;
  timestamp: string;
  step?: ResearchStep | null;
  counters?: ProgressCounters | null;
  payload?: Record<string, unknown>;
}

export interface BenchmarkCase {
  case_id: string;
  question: string;
  category: string;
  expected_facts: string[];
  forbidden_myths: string[];
  expect_contradiction: boolean;
  expected_conflict_topic: string | null;
  ground_truth_version?: string;
  as_of_date?: string | null;
  time_sensitive?: boolean;
  review_policy?: string;
}

export interface CaseEvalResult {
  case_id: string;
  question: string;
  run_id: string;
  deterministic: {
    citation_integrity_rate: number;
    section_source_coverage: number;
    quote_verification_rate: number;
    invalid_citations: string[];
    uncited_sections: string[];
  };
  fact_recall: number;
  matched_facts: string[];
  missing_facts: string[];
  myth_avoidance: number;
  triggered_myths: string[];
  contradiction_match: boolean;
  composite_score: number;
  judge_notes: string;
  benchmark_version?: string | null;
  as_of_date?: string | null;
}

export interface EvalSuiteReport {
  eval_id: string;
  created_at: string;
  suite_name: string;
  benchmark_suite_version?: string | null;
  benchmark_as_of_date?: string | null;
  fixture_suite_version?: string | null;
  fixture_total_cases?: number | null;
  average_composite_score: number;
  average_fact_recall: number;
  average_citation_integrity: number;
  contradiction_accuracy: number;
  results: CaseEvalResult[];
}

export type RunStatus = "running" | "completed" | "failed" | "cancelled";

export interface RunStatusInfo {
  run_id: string;
  topic?: string;
  status: RunStatus;
  error: string | null;
  event_count: number;
  /** Authoritative run start timestamp in Unix epoch seconds (as returned by the backend). */
  started_at?: number | null;
}

export interface HealthStatus {
  status: string;
  today?: string;
  pdf_support?: boolean;
  max_sources_cap?: number;
  depth_budgets?: {
    quick: number;
    standard: number;
    deep: number;
  };
  running_research?: RunStatusInfo[];
  configured_llm_providers: string[];
  tavily_enabled: boolean;
  keyless_connectors: string[];
  cache_stats: {
    search_entries: number;
    search_cache_hits_saved: number;
    page_entries: number;
    page_cache_hits_saved: number;
    total_calls_saved: number;
    ttl_hours: number;
  };
  saved_runs_count: number;
}
