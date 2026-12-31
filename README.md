# AI Research Agent - Adversarial Evidence-Graph AI Research Engine

An AI research assistant designed around free provider tiers, with a CLI and an interactive **web workbench** for reading cited, cross-checked reports. Provider availability, quotas and billing policies can change; check your account before running live research or evaluations. The offline example and local regression suite do not require provider keys.

## What Makes This Agent Different
- **Atomic Claim Decomposition + Verbatim Receipt Verification**: Extracts granular claims and checks whole-token receipts against retrieved or cached source text, retaining meaningful numeric punctuation. This detects many altered quotes, but does not prove that a source is true, that the quoted passage entails the claim, or that a summary is complete.
- **Adversarial "Red-Team Skeptic" Loop**: Deliberately generates counter-queries to hunt for conflicting evidence, outdated assumptions, and limitations.
- **Signed Evidence Graph & Conflict Dossiers**: Maps `SUPPORTS (+)`, `CONTRADICTS (-)`, `SUPERSEDES`, and `NUANCES` edges across sources, classifies *why* sources disagree, and runs primary-source tie-breaker searches.
- **3-Layer SQLite Cache & Full Step Traceability**: Caches search results, cleaned web pages, and every research step locally (`data/evidentia.db`) to minimize free API usage and allow instant offline inspection (`evidentia inspect <run_id>`).
- **Automated Ground-Truth Evaluation Harness**: Grades reports against curated Golden Q&A benchmarks (deterministic citation/quote integrity + ground-truth fact recall + contradiction detection accuracy).

## Quick Start

1. **Copy `.env.example` to `.env`** and add at least one free, no-credit-card API key:
   - **Google Gemini (Recommended Primary)**: https://aistudio.google.com/apikey
   - **Groq (Recommended Fast Extractor)**: https://console.groq.com/keys
   - **Tavily (Optional Web Search, 1,000/mo free)**: https://app.tavily.com/ *(falls back automatically to keyless DuckDuckGo + Wikipedia + arXiv + Hacker News)*
2. **Set up the virtual environment & check health**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   evidentia doctor
   ```
   *(On Windows PowerShell: `.\.venv\Scripts\python.exe -m evidentia doctor`)*
3. **Run your first research report in the CLI**:
   ```bash
   evidentia research "Are solid-state EV batteries commercially viable?"
   ```
4. **Inspect every step, cached source, and conflict (0 API calls)**:
   ```bash
   evidentia inspect
   ```
5. **Run the Golden Q&A Evaluation Suite**:
   ```bash
   evidentia eval --limit 3
   ```
6. **Launch the web workbench (one command)**:
   ```bash
   evidentia serve
   ```
   Then open `http://127.0.0.1:8000` and click **Open the example report** (works before you add any API key) or ask a live question.

## Using the Web Workbench
- **Cited reports**: every `[S#]` citation is a clickable chip that shows the exact supporting quote and whether it was confirmed on the page; **Read in source** opens the retrieved text with every quote highlighted.
- **Disagreements side by side**: each conflict shows both views, the sources behind them, why they differ, and whether it was resolved.
- **Live progress you can leave**: runs have their own URL (`/runs/<id>`). Refreshing or reconnecting resumes the progress stream, and **Stop** cancels a run.
- **Export and share**: download Markdown, print or save as PDF, or copy a local link to a report stored in this instance.
- **History and Quality**: reopen or delete saved reports offline, and run the benchmark checks from the browser.
- **Light, dark, or system theme** with four accent colours, keyboard shortcuts (`/` focuses the question box), and a mobile layout.

## Local verification (no live provider calls)

The existing pip setup still works. For reproducible dependencies use the committed
Python lockfile with [uv](https://docs.astral.sh/uv/), and the committed npm lockfile:
```bash
uv sync --locked --extra dev
uv run --locked --extra dev python -m pytest -q
uv run --locked --extra dev evidentia --help
uv run --locked --extra dev evidentia eval --list

cd web
npm ci --ignore-scripts --no-audit --no-fund
npm test
npm run build
npm run test:browser
```

The Python suite clears provider credential variables and blocks external Python DNS
and socket connections, using fake providers, temporary SQLite databases, and mock
transports. The frontend unit/utility suite uses Node's built-in test runner; building
type-checks and regenerates `src/evidentia/api/static/`.

The integrated Chromium regression gate (`cd web && npm run test:browser`) launches the
real FastAPI app and packaged static bundle via `scripts/mock_workbench_server.py`
(loopback-only socket guard, zero API keys, temporary SQLite database, scripted live
runs) and drives real headless Chromium over CDP with zero extra npm dependencies. It
verifies demo provenance, live start/SSE `?from=` reconnect and atomic conflict
replacement, cooperative cancellation with zero ghost reports, navigation/Unicode
history search/404 contracts, Evidence Map theming/fullscreen/per-report isolation,
320–1280 px responsive containment, `@media print` wrapping/link safety, and keyboard
accessibility/focus handoff. If no local Chromium binary is available (overrideable via
`EVIDENTIA_CHROMIUM_PATH`), the script exits with code `2` (`BLOCKED`) rather than
skipping assertions. None of these offline suites benchmark live provider availability
or live model accuracy.

A manually triggered **Offline verification** GitHub Actions workflow is provided
for the same checks. It does not run automatically (to conserve Actions usage) or
upload artifacts. Run it explicitly when hosted verification is desired.

## Security and reliability boundaries

- The workbench is designed for local-only use: `evidentia serve` binds only to local
  loopback interfaces (`127.0.0.1`, `localhost`, or `::1`). The server rejects
  missing, duplicate, malformed, or non-local `Host` headers; on state-changing
  requests it rejects `Sec-Fetch-Site: cross-site` and any present `Origin` header
  that is not the request's actual same-origin or an explicitly allowed local dev
  origin (`http://localhost:5173`, `http://127.0.0.1:5173`, `http://[::1]:5173`),
  while continuing to allow non-browser local clients that omit `Origin`. Saved
  reports and in-flight progress live in local SQLite and process memory respectively;
  a server restart cannot resume an in-flight provider request. A copied local link
  does not publish the report.
- In-memory write rate-limiter buckets (60 s sliding window, bounded client map) and
  terminal live-run / evaluation-job entries (10 min / 30 min TTL with bounded counts)
  are evicted automatically via a debounced one-shot event-loop timer (no busy polling)
  as well as on run/job access; active in-flight jobs are never evicted, and `/api/health`
  reads a side-effect-free snapshot on the owning event loop.
- On POSIX systems, newly created dedicated local data directories (such as `data/` or
  new subdirectories under a custom `EVIDENTIA_DB_PATH`) are restricted to mode `0700`
  immediately upon creation, and local SQLite database files (including WAL/SHM
  sidecars) are validated via `O_NOFOLLOW` descriptor-based `fchmod` to mode `0600`
  before every SQLite connection. Symbolic links for database files or WAL/SHM sidecars
  are rejected explicitly, and POSIX file permission enforcement fails closed if `0600`
  cannot be applied or verified (custom `EVIDENTIA_DB_PATH` locations on POSIX must
  reside on a filesystem supporting POSIX mode bits). Because SQLite itself opens
  databases by path, full protection against concurrent path replacement requires
  keeping the database inside a trusted private (`0700`) parent directory. Pre-existing
  parent directories are never modified; if an existing target directory is group- or
  world-accessible, Evidentia logs a non-destructive warning. On non-POSIX platforms
  (such as Windows), OS/filesystem ACLs govern access instead.
- Untrusted page fetches use validated public addresses, pin each TCP connection
  to an accepted IP while retaining the logical HTTP Host and TLS hostname, and
  revalidate redirects. Environment proxies and unexpectedly compressed responses
  are not used for such fetches; some sites may therefore be unavailable. HTTP and
  PDF content is capped; these measures are defense in depth, not a guarantee against
  every network, parser or prompt-injection risk.
- Consensus and authority tiers are heuristic evidence indicators, not
  calibrated probabilities or independent assessments of truth. A verified
  receipt is not by itself proof of a claim. If no usable claims are obtained,
  research fails explicitly rather than generating a purported sourced conclusion.
- SQLite cache keys use a versioned contract (`v4::...` for search and
  `v4::<canonical_url>` for pages) built from conservative URL normalization:
  scheme/host casing, empty origin paths (`/`), client-side `#fragment`s, and
  explicitly supported ad/campaign tracking parameters (`utm_source`, `utm_medium`,
  `utm_campaign`, `utm_term`, `utm_content`, `utm_id`, `fbclid`, `gclid`, `dclid`,
  `msclkid`, `mc_cid`, `mc_eid`, `igshid`) are normalized, while distinct origins
  (`http` vs `https`, `www.` vs apex, explicit ports), path slashes/casing, and
  ordered/repeated/blank or semantic query parameters (such as `ref`) remain distinct.
  Legacy unversioned, `v2`, and `v3` cache rows are never read by `v4` lookups and are not
  destructively migrated or deleted on startup; they expire naturally via TTL
  (`clear(expired_only=True)`) or explicit cache clearing. Expired `search_cache` and
  `page_cache` rows are pruned transactionally using UTC datetime comparison via
  `ResearchCache.prune_expired()` (bounded batch size and scan cap), amortized
  write-triggered housekeeping (no background polling loop), and `clear(expired_only=True)`
  without ever touching saved reports, step traces, or evaluation history.
- Research depth source budgets are governed by `EVIDENTIA_MAX_SOURCES` (range `2–30`,
  default `14`): `quick` (Brief) uses up to `min(cap, 5)` sources, `standard` (Balanced)
  uses up to `min(cap, 10)` sources, and `deep` (Thorough) uses up to `cap` sources
  across initial retrieval, red-team skeptic counter-searches, and tie-breaker searches.
  Actual source counts depend on available retrievable evidence and never exceed the
  effective budget; `/api/health`, `evidentia doctor`, `evidentia research`, and the
  workbench depth selector all report the active effective limits for your configured cap.
- The Wikipedia connector uses the documented MediaWiki TextExtracts intro contract
  (`exintro=1`, `explaintext=1`, `exchars<=1200`, `exlimit<=20`, `redirects=1`) with
  bounded-concurrency per-title fallback on partial batch responses and sanitized
  `list=search` snippet fallback on extract failure. Intro extracts are labeled as
  `intro_extract` (never full-page text) so hydration either fetches the actual article
  or keeps honest excerpt-only provenance.
- Source hydration (`RetrievalManager.hydrate_sources`) uses bounded concurrency
  (default max 4 concurrent fetches) and bounded ranked candidate backfill (capped at
  `min(30, max(2 * max_sources, max_sources + 4))` attempts by default). Failed, empty,
  or too-thin fetches (`< 40` chars, below claim-extraction minimum) are never cached
  and are backfilled by later ranked candidates while preserving deterministic rank
  ordering, contiguous `S#` IDs, Stage 6 tie-breaker caps, and the fail-closed
  no-evidence guard.
- Source date normalization validates real Gregorian calendar dates (including leap
  years such as `2024-02-29` and `2000-02-29`, while rejecting impossible dates such
  as `2025-02-31`, `2023-02-29`, and `1900-02-29`) across the supported historical
  range `1900` through `current UTC year + 1`. Metadata provenance is tracked
  explicitly (`published`, `created`, `modified`, `unknown`) with `published`
  precedence over `created`, `modified`, and generic/unclassified date tags, and
  invalid raw dates never leak as confirmed publication metadata. Page-cache date
  provenance is persisted non-destructively in a companion `page_cache_meta` table
  (`ON DELETE CASCADE`); pre-existing cached rows remain readable without migration,
  re-validate stored dates on read, and default unannotated legacy dates conservatively
  to `unknown`.
- Source authority classification (`classify_authority_tier`) evaluates the actual linked
  resource's normalized hostname (case-insensitive, port/userinfo/trailing-dot/`www.`
  stripped) rather than inheriting the discovery connector's tier—so established media,
  academic papers, and official documentation discovered via community connectors (such as
  Hacker News) retain their true tier only when the linked article's actual content is
  retrieved, while community discussions remain bound to `news.ycombinator.com`
  (`community_opinion`) and never attach HN commentary to external articles, and arbitrary
  prefixes (such as `docs.*`) are never auto-trusted. Independence and domain
  diversity accounting (`extract_site_key` in backend ranking and frontend evidence ratings)
  groups subdomains and port variants under one registrable site (preserving distinct
  organizations under multi-part public suffixes such as `.co.uk`/`.ac.uk`) without altering
  strict resource-identity cache keys.
- SQLite schema initialization is memoized per canonical path and file identity
  (`st_dev`, `st_ino`) and API storage handles (`ResearchCache`/`TraceStore`) are reused
  atomically per `(canonical_db_path, ttl_hours)` without sharing cross-thread SQLite
  connections (every `Database.connect()` still opens a thread-owned connection and enforces
  POSIX file-permission checks). Deleted, replaced (new inode), or distinct database paths
  initialize independently; in-place non-empty file overwrites that preserve the same inode
  while the server is running are not auto-detected (restart the server or replace the file
  atomically). Background research/evaluation job startup (`ResearchPipeline.from_settings`)
  runs off the event loop via `asyncio.to_thread`, and single-pass HTML/PDF page extraction
  runs on a dedicated bounded `ThreadPoolExecutor` (max 4 concurrent workers—permits remain
  held until worker threads finish even on task cancellation or PDF timeout), while
  lightweight quote verification (~7 ms/claim on 20 KB pages) remains inline. Note that
  pure-Python HTML parsing in threads remains bounded by the CPython GIL under concurrent
  CPU load.
- LLM rate-limit pacing and retry cooldown boundaries are coordinated process-locally per
  provider quota identity (hashed API key fingerprint + normalized endpoint with default
  `:80`/`:443` port normalization + model via `ProviderQuotaThrottle`) so concurrent research
  and evaluation jobs share pacing and `429` cooldown windows without exposing raw API keys
  or stalling unrelated providers/accounts. Provider SDK internal retries are disabled
  (`max_retries=0` for OpenAI-compatible clients, single-attempt HTTP options for Gemini) and
  `response_format` compatibility retries pace through the shared throttle so retries cannot
  bypass pacing. Structured HTTP `Retry-After` headers (delta-seconds or HTTP-date) are
  recorded in full on the shared throttle; when a provider's required cooldown exceeds the
  router's single-retry wait cap (10 s by default), the router fails over to the next
  provider instead of issuing premature retries. Usage accounting (`call_count`, token totals,
  `providers_used`) is isolated per run via `LLMRouter.scoped()` so concurrent runs never
  reset or mix metrics. Direct `run_eval_suite()` calls validate `limit` (`1–10`, matching
  API/CLI bounds, or `None` for the full suite) and `depth` before scheduling any provider
  work. Pacing is process-local (not a cross-process quota service) and reduces burst
  rate-limit errors rather than guaranteeing zero upstream `429` responses.
- Research cancellation (`POST /api/research/{run_id}/cancel` or **Stop research**) is
  cooperative: it sets a shared cancellation signal, cancels the active asyncio task and
  pending child search tasks, transitions the live run promptly to immutable terminal
  `cancelled` status, and prevents scheduling any subsequent stages, provider calls,
  hydration waves, or late SQLite report saves. Every pipeline run owns a cancellation
  controller synchronized at the SQLite report-commit boundary: if cancellation wins before
  `COMMIT`, the transaction rolls back cleanly with no report persisted; if `COMMIT` already
  completed first, `completed` status and the saved report are preserved without late
  overwrites. Native async provider calls (OpenAI-compatible clients and Gemini `aio`)
  abort in-flight HTTP requests cooperatively; already-running synchronous work (such as
  DuckDuckGo searches bounded by `DDGS(timeout=...)` on a dedicated 4-worker pool or PDF
  extraction checking cancellation and timeout deadlines between pages) completes within
  bounded limits rather than force-terminating OS threads. Upstream AI or search requests
  already dispatched before cancellation takes effect may still incur provider usage or
  quota.
- Parallel search phases (Stage 2 initial searches, Stage 4 skeptic counter-searches, and
  Stage 6 tie-breaker searches) stream completed query steps incrementally as each query
  finishes under a bounded concurrency cap (max 4 concurrent searches per phase), while
  preserving planned query order for deterministic hit ranking, `S#`/`C#` IDs, source
  budgets, and Evidence Graph construction. Any error or cancellation cancels and drains
  all remaining pending search tasks cleanly with zero stray task exceptions.
- Live progress streaming (`ProgressEvent`) emits explicit `stage_start` events for every
  active phase including page reading (`extract`), typed cumulative `counters`
  (`searches`, `sources`, `claims`, `conflicts` across extraction, skeptic, and tie-breaker
  stages without parsing display strings or double-counting), and authoritative
  `conflicts_updated` snapshots that replace the live conflict list atomically (pruning
  stale IDs, including resetting to zero conflicts after tie-breaker re-arbitration).
- SSE live streaming (`/api/research/{run_id}/stream`) tags every event with a 0-based
  monotonic `id:` and accepts both `Last-Event-ID` headers and `?from=<index>` query
  cursors (taking `max(from, last_event_id + 1)` while safely ignoring malformed/oversized
  `Last-Event-ID` values and bounding `from`). Manual reconnects resume strictly after the
  last confirmed event cursor, duplicate or reordered stale events are ignored monotonically,
  terminal states (`completed`/`failed`/`cancelled`) stay immutable, active runs remain
  connected while viewing example reports, and page reloads restore the elapsed timer from
  the authoritative server `started_at` timestamp (documented in Unix epoch seconds and
  converted to milliseconds on the client). Note that in-memory live runs are not persisted
  across server process restarts.
- Golden Q&A benchmarks (`src/evidentia/evals/benchmarks.json`) declare explicit
  `ground_truth_version`, `as_of_date` (`YYYY-MM-DD`), `time_sensitive`, and
  `review_policy` metadata. Time-sensitive cases (such as commercialization timelines,
  medical/epidemiology debates, and evolving technical standards) are anchored to their
  `as_of_date` rather than unanchored "today" wording, and `load_benchmark_suite()`
  validates these fields offline. When updating mutable ground-truth facts during an
  explicit maintenance review, verify against authoritative primary sources, increment
  `ground_truth_version` and `as_of_date`, and keep `case_id` stable—never silently
  overwrite or regrade historic evaluation rows stored in SQLite (historic unversioned
  `EvalSuiteReport` records remain readable and clearly labeled as legacy baselines).
- The built-in example report (`demo_solid_state_2026` via **Open the example report** /
  `POST /api/demo/seed`) is an explicit offline synthetic fixture (`is_demo_fixture=True`,
  fixed snapshot datetime `2026-06-20`, `fixture_version`, `fixture_notice`) with
  explicitly labeled historical example model metadata. It exists solely for zero-key UI
  and workflow exploration and is not live AI output or proof of current factual accuracy.
