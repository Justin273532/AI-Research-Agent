# AI Research Agent - Adversarial Evidence-Graph AI Research Engine

A **$0-cost, no-credit-card** AI research assistant with a CLI and an interactive **web workbench** for reading cited, cross-checked reports.

## What Makes This Agent Different
- **Atomic Claim Decomposition + Verbatim Receipt Verification**: Extracts granular claims with exact quotes and programmatically checks quotes against cached source text so the model cannot fabricate what a source said.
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
- **Export and share**: download Markdown, print or save as PDF, or copy a link to the report.
- **History and Quality**: reopen or delete saved reports offline, and run the benchmark checks from the browser.
- **Light, dark, or system theme** with four accent colours, keyboard shortcuts (`/` focuses the question box), and a mobile layout.

## Developing the Frontend
The React + TypeScript source lives in `web/`. A production build is written into `src/evidentia/api/static/` and ships inside the Python package, so `evidentia serve` needs no Node.js at runtime.
```bash
npm --prefix web install
npm --prefix web run dev     # hot-reload UI on :5173, proxies /api to evidentia serve on :8000
npm --prefix web run build   # rebuild the bundled UI after changing web/src
```

## Retrieval Notes
- Long pages are reduced to the passages most relevant to your question (BM25) before claims are extracted, instead of being cut off at a fixed length.
- PDFs (for example arXiv papers) are read with `pypdf`, and publication dates are taken from page metadata when available.
- Numbers in a claim must appear in its quote or source text, or the claim is flagged with a note explaining why.
