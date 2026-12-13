# AI Research Agent - Adversarial Evidence-Graph AI Research Engine

A **$0-cost, no-credit-card** AI research assistant in an interactive 3-Pane **Investigative Workbench GUI**.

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
6. **Launch the 3-Pane Investigative Workbench GUI (1 single command!)**:
   ```bash
   evidentia serve
   ```
   Then open `http://127.0.0.1:8000` in your browser and click **Load Demo** (works even before adding API keys!) or run a live investigation.
   *(A standalone React + TypeScript + React Flow frontend is also included in `web/` for separate frontend deployments.)*
