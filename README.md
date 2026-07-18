# AI Business Analyst Agent

An AI agent that takes raw business data (CSV/Excel) and produces a
comprehensive, LLM-written business report — charts, KPIs, insights,
recommendations, and an executive summary.

## Status

**Phase 1 (Read → Clean → Analyze → Charts → KPIs): ✅ done and tested.**
**Phase 2 (LLM Insights → Recommendations → Executive Summary): ✅ done and tested.**
**Phase 3 (Agents → Conversation Memory → Chat with Data → Professional Report): ✅ done and tested.**

The project is feature-complete end to end: upload a CSV/Excel file, get a
cleaned dataset with KPIs and charts, ask follow-up questions in a chat
that can query the live data, and export a polished .docx business report.

## Stack

- **Data**: pandas, numpy
- **Charts**: matplotlib
- **API**: FastAPI + uvicorn
- **LLM**: OpenAI GPT (`gpt-4o-mini` by default), OpenAI function-calling for agent orchestration
- **Report output**: python-docx

## Project Structure

```
AI-Business-Analyst-Agent/
├── .vscode/                               # VS Code run configs (launch.json, settings.json)
├── app/
│   ├── main.py                          # FastAPI entrypoint (all endpoints)
│   ├── streamlit_app.py                 # Streamlit website — all 3 phases, one page
│   └── session_store.py                 # Phase 3: in-memory session storage (used by FastAPI)
├── agents/
│   ├── business_analyst_agent.py        # Phase 2: orchestrates insights/recs/summary
│   ├── tools.py                         # Phase 3: DataContext + tool schemas for chat
│   ├── chat_agent.py                    # Phase 3: tool-calling chat loop
│   └── conversation_memory.py           # Phase 3: per-session message history
├── charts/                               # Generated PNG charts land here
├── data/                                  # Sample / working datasets
├── prompts/
│   ├── system_prompt.txt                  # Report-writing analyst persona
│   ├── chat_system_prompt.txt             # Chat-with-data persona (Phase 3)
│   ├── insights_prompt.txt
│   ├── recommendations_prompt.txt
│   ├── executive_summary_prompt.txt
│   └── prompt_builder.py                  # Loads templates, fills in real data
├── reports/                               # Phase 3: generated .docx reports land here
├── tests/                                 # pytest test suite
├── uploads/                               # User-uploaded raw files
├── utils/
│   ├── data_loader.py                     # Step 1: Read Data
│   ├── data_cleaner.py                    # Step 2: Clean Data
│   ├── data_analyzer.py                   # Step 3: Analyze Data
│   ├── chart_generator.py                 # Step 4: Create Charts
│   ├── kpi_calculator.py                  # Step 5: Generate KPIs
│   ├── llm_client.py                      # OpenAI wrapper + offline MockLLMClient (incl. .chat())
│   ├── report_generator.py                # Phase 3: builds the final .docx report
│   └── pipeline.py                        # Chains Phase 1 + Phase 2 together
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then choose a provider and add your key — see below
```

### Choosing an LLM provider: OpenAI or Gemini

This project supports either provider, controlled by `LLM_PROVIDER` in `.env`
(no extra package needed for Gemini — it reuses the `openai` library via
Google's official OpenAI-compatible endpoint):

**Gemini (free tier, no credit card required):**
```
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key-here
```
Get a free key at https://aistudio.google.com/app/apikey — takes about a
minute, no billing setup. The free tier covers the default model
(`gemini-3.5-flash`) within daily/per-minute quotas, which is plenty for
this app's normal use. If you hit a quota error, the app will show a
clear message rather than crash. Google periodically retires older model
names (this project was bitten by `gemini-2.5-flash` being deprecated) —
if you ever see a 404 "model not found" error, set `GEMINI_MODEL` in
`.env` to whatever Google's current docs list at
https://ai.google.dev/gemini-api/docs/models.

**OpenAI (requires billing set up):**
```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here
```
Get a key at https://platform.openai.com/api-keys — you'll need a
payment method on the account, since OpenAI's free trial credits expire.

Either way, `USE_MOCK_LLM=true` overrides the provider choice and runs
fully offline (see below).

## Run Phase 1 only (CLI, no LLM/API key needed)

```bash
python -m utils.pipeline data/your_file.csv --phase1-only
```

## Run Phase 1 + Phase 2 together (CLI)

```bash
python -m utils.pipeline data/your_file.csv
```

Prints cleaning report, analysis, KPIs, LLM-generated insights,
recommendations, and executive summary as JSON. Saves charts to `charts/`.

### Developing without any API key

Set `USE_MOCK_LLM=true` in `.env` (or as an env var) to swap in a
deterministic `MockLLMClient` that returns placeholder-shaped output. This
lets you verify the whole pipeline — prompt building, JSON parsing, API
wiring — without spending API calls or needing credentials from either provider.

```bash
USE_MOCK_LLM=true python -m utils.pipeline data/your_file.csv
```

## Running in VS Code

1. **Open the folder**: `File > Open Folder...` → select the
   `AI-Business-Analyst-Agent` folder (make sure this is the folder VS
   Code opens, not its parent — `.vscode/` needs to sit at the root).
2. **Create the virtual environment** (Terminal → New Terminal, inside VS Code):
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Select the interpreter**: `Ctrl+Shift+P` (`Cmd+Shift+P` on Mac) →
   "Python: Select Interpreter" → choose `./venv/bin/python`. (A
   `.vscode/settings.json` is already included pointing at it, so VS
   Code should pick it automatically once the venv exists.)
4. **Add your API key**: copy `.env.example` to `.env` and fill in
   `OPENAI_API_KEY` (or set `USE_MOCK_LLM=true` to try everything offline first).
5. **Run it** — two options:
   - **Run and Debug panel** (`Ctrl+Shift+D`): pick "Streamlit Website"
     or "FastAPI (Uvicorn)" from the dropdown and press ▶️. Configs for
     both, plus CLI-only runs, are pre-defined in `.vscode/launch.json`.
   - **Terminal**, same as running it anywhere else (see below).

If the Python extension prompts to install `ms-python.python` /
`ms-python.debugpy`, accept it — those are recommended in
`.vscode/extensions.json` and required for the debug configs to work.

## Run the website (Streamlit)

Yes — there's now a full Streamlit UI at `app/streamlit_app.py` that ties
all three phases together in one page: upload → KPIs/charts → AI
insights → chat with your data → download the professional report.

```bash
streamlit run app/streamlit_app.py
```

Opens automatically at `http://localhost:8501`. It calls the same
pipeline/agent code as the FastAPI app directly (no separate server
needed) — the two are independent front ends over the same backend
logic, so you can use either one.

To try the whole website without an API key: `USE_MOCK_LLM=true streamlit run app/streamlit_app.py`.

## Run the API

```bash
uvicorn app.main:app --reload
```

**Stateless (single request, no memory):**
- `GET  /` — health check
- `POST /analyze` — Phase 1 only: upload CSV/XLSX → cleaning + analysis + KPIs + chart URLs
- `POST /generate-report` — Phase 1 + 2: upload CSV/XLSX → full report JSON
  (adds `insights`, `recommendations`, `executive_summary`)

**Stateful (Phase 3 — session-based, supports chat):**
- `POST /upload` — upload CSV/XLSX → runs Phase 1, creates a session, returns `session_id`
- `POST /chat` — `{"session_id": "...", "message": "..."}` → ask a follow-up
  question; the agent calls tools (`list_columns`, `get_kpis`, `query_data`,
  `aggregate_data`, `get_correlation`) against the live dataset as needed,
  and remembers the conversation across calls
- `POST /generate-professional-report` — `{"session_id": "..."}` → runs
  Phase 2 (if not already run) and builds a polished `.docx` report with
  a title page, KPI tables, embedded charts, insights, and a
  color-coded recommendations table

**Shared:**
- `GET /charts/{filename}` — fetch a generated chart image
- `GET /reports/{filename}` — download a generated `.docx` report

### Example: full Phase 3 flow

```bash
# 1. Upload and create a session
curl -X POST http://127.0.0.1:8000/upload -F "file=@data/sample_sales.csv"
# -> {"session_id": "...", "kpis": {...}, "chart_urls": [...]}

# 2. Ask follow-up questions (repeat with the same session_id)
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "<id>", "message": "What are the top 3 products by revenue?"}'

# 3. Generate the final polished report
curl -X POST http://127.0.0.1:8000/generate-professional-report -H "Content-Type: application/json" \
  -d '{"session_id": "<id>"}'
# -> {"report_url": "/reports/<id>.docx"} — download via GET
```

### Example: stateless one-shot report

```bash
curl -X POST http://127.0.0.1:8000/generate-report -F "file=@data/sample_sales.csv"
```

## How KPI / column detection works

`kpi_calculator.py` and `data_analyzer.py` use **name-based heuristics**
(e.g. a column containing "revenue"/"sales"/"amount" is treated as the
revenue column) since the schema isn't known ahead of time. ID-like
columns (e.g. `customer_id`, near-unique integer columns) are
automatically excluded from numeric statistics/charts so they don't
pollute distributions or correlations.

## Roadmap

**Phase 2 — LLM Integration ✅**
- `prompts/`: templates for insights, recommendations, executive summary
- Feeds the Phase 1 `analysis` + `kpis` dict (not raw rows) into GPT to
  keep token usage low and outputs grounded in real numbers
- Three chained, focused LLM calls (`agents/business_analyst_agent.py`):
  insights → recommendations (references the insights) → executive
  summary (references both)
- Every prompt instructs the model to cite specific numbers from the data
  and never invent figures
- Offline `MockLLMClient` lets you test the full pipeline without an API key

**Phase 3 — Agents ✅**
- `agents/tools.py`: a `DataContext` bound to one session's live DataFrame,
  exposed to the model as OpenAI function-calling tools (`list_columns`,
  `get_kpis`, `get_analysis_summary`, `query_data`, `aggregate_data`,
  `get_correlation`) — the chat agent queries the actual data instead of
  only reasoning over the static Phase 1/2 summary
- `agents/chat_agent.py`: the tool-calling loop (ask → tool call → tool
  result → repeat, up to a capped number of iterations so every request
  terminates)
- `agents/conversation_memory.py`: per-session message history in
  OpenAI's native format, trimmed to a sliding window so long
  conversations don't blow up token usage/cost
- `app/session_store.py`: in-memory `session_id → (dataframe, KPIs,
  analysis, chat memory)` store so the user doesn't re-upload the file
  for every chat message
- `utils/report_generator.py`: assembles everything into a polished
  `.docx` — title page, KPI tables, embedded charts, insights,
  color-coded recommendations table, and a data-cleaning appendix

### Known limitations / next steps for production

- **Sessions are in-memory and single-process.** Restarting the server
  loses all sessions. For production, move `SESSIONS` to Redis/a DB and
  persist the DataFrame (e.g. as parquet in blob storage) instead of
  keeping it in a Python dict.
- **`query_data`'s filter expressions** go through `pandas.DataFrame.query()`
  with a regex allow-list and keyword blocklist as defense-in-depth. This
  is reasonably safe for a single-tenant/internal tool, but for a
  multi-tenant public deployment consider replacing it with fully
  parameterized filters (no expression parsing at all).
- **No authentication** on any endpoint — add API keys/auth before
  exposing this beyond localhost.
- **Conversation memory** is a simple sliding window (drops old turns).
  A production version might summarize dropped turns instead of
  discarding them, to preserve long-conversation context more gracefully.
