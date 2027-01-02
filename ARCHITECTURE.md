# InsightForge - Architecture

How the application is put together and what happens when you use it. See [README.md](README.md) for features and
[SETUP.md](SETUP.md) for installation.

## 1. Design principles

1. **Compute, then explain.** Figures come from pandas, SQLite or statsmodels. The AI writes code and text.
2. **Calculations are separate from screens.** `analytics.py` has no Streamlit code, so it can be tested directly.
3. **Work without keys.** Anything that does not need language understanding runs offline.
4. **Never change the upload.** Type changes and cleaning work on copies.
5. **No stale results.** Results are tied to their dataset and dropped when its contents change.

## 2. Overview

```mermaid
flowchart TD
    U[User in browser] --> APP[app.py: sidebar, data loading, roles, tabs]
    AUTH[auth.py] --> APP
    APP --> V[views.py: one function per tab]
    V --> AN[analytics.py: calculations]
    V --> AG[agent.py: AI workflows]
    V --> SQL[sql_engine.py: read-only SQLite]
    V --> RAG[rag.py: document search]
    V --> REP[reports.py, summary.py, report_charts.py]
    AG --> LLM[llm.py: provider router]
    SQL --> LLM
    RAG --> LLM
    AG --> SB[sandbox.py] --> CH[sandbox_runner.py: child process]
    REP --> AN
```

The app is a single Streamlit process. There is no separate backend or database server. Supabase is used only for
login, and the AI providers are external services.

## 3. Modules

| File | Responsibility |
|---|---|
| `app.py` | Entry point: login gate, uploads, dataset selection, role-filtered tabs, history, stale-result removal |
| `views.py` | Screen code for every tab |
| `analytics.py` | Loading, column roles, cleaning, quality, comparisons, forecasting, segments, what-if, caching |
| `agent.py` | Prompts and the LangGraph question pipeline; suggestions, root cause, explanations |
| `llm.py` | Provider router, failover, optional embeddings |
| `sandbox.py`, `sandbox_runner.py`, `code_policy.py` | Restricted execution of generated code |
| `sql_engine.py` | English to SQL, and read-only query execution |
| `rag.py` | Text extraction, chunking, retrieval and cited answers |
| `evaluation.py` | Benchmark questions, answer checking, number traceability |
| `charts.py` | Theme, automatic charts, chart builder, waterfall |
| `reports.py`, `summary.py`, `report_charts.py` | Text and PDF reports, executive summary, PDF charts |
| `auth.py` | Supabase login, roles and permissions, demo mode |
| `config.py` | Environment variables, limits, providers |
| `list_models.py` | Standalone tool to list or probe the models a key can use |
| `tests/` | Automated tests |

## 4. How a rerun works

Streamlit runs `app.py` from the top after every click. Each run:

1. Initialises session state and checks the user and role.
2. Loads uploaded and sample files (parsing is cached).
3. Compares each dataset's fingerprint with the last run. If the contents changed under the same name, its old
   results are removed.
4. Applies the user's column types to copies.
5. Renders every tab the role is allowed to see. An error in one tab does not stop the others.
6. Draws the history in the sidebar, after the tabs, so it includes new answers.

Because every tab renders on every run, slow checks (quality score and cleaning proposals) are cached by a hash of
the data, column names, types and user-chosen types.

## 5. Question pipeline (AI Analyst)

```mermaid
flowchart LR
    Q[Question and recent turns] --> G[Generate pandas code]
    G --> E[Execute in sandbox]
    E -- success --> I[Explain result]
    E -- error --> R[Repair, up to 2 times]
    R --> E
    E -- still failing --> F[Show error and code]
```

The context for a follow-up is the last three successful turns on the same dataset: question, code and a shortened
result. Each new piece of code must be complete by itself.

## 6. Running generated code safely

| Layer | What it does |
|---|---|
| Static policy (`code_policy.py`) | Rejects imports, file and network access, private attributes and dangerous names before running |
| Separate process | A fresh Python process with a small environment that contains no API keys |
| Limits | 20 second timeout; memory cap on Linux and macOS (not on Windows) |
| Data exchange | Input is a pickle written by the app; output returns as JSON, never pickle; at most 1,000 rows |

This is defence in depth, not a container or virtual machine.

**SQL** runs on an in-memory copy. SQLite's authorizer permits reading only, `query_only` is set, queries are
stopped after 10 seconds, and at most 5,000 rows are returned.

## 7. Calculation engines

**Column roles.** Each column is classed as ID, numeric, date, categorical or text. User choices override the guess
everywhere.

**Forecasting.** Data is grouped by day, week or month; partly covered first and last periods can be dropped. Each
model is scored on up to five rolling windows it was not trained on, and the lowest average error wins. The rating
uses error size, history length, gaps and unusual values. Its thresholds are practical choices, not statistics.

**Root cause.** Code computes the period comparison, per-group changes, price-volume-mix, correlations and recent
trend. Only that evidence goes to the AI. Price-volume-mix adds up exactly to the revenue change.

**Documents.** Text is split into overlapping chunks. Search uses Gemini embeddings if a Google key exists,
otherwise TF-IDF. Weak matches are discarded so the app can say it found nothing.

## 8. AI provider router

Providers are tried in `LLM_PROVIDER_ORDER`. Several keys per provider are allowed. A provider that reports a rate
limit is skipped for 60 seconds. If all fail, the tab shows a message and non-AI features keep working.

## 9. Login and permissions

With Supabase configured, the role is read from the user's `app_metadata.role`, which users cannot edit. Without it
the app runs in demo mode with no authentication. The tab permissions are the `PERMISSIONS` table in `auth.py`.

## 10. State and storage

Everything about a session (history, results, cleaned copies, column types, explanations) lives in memory and is
lost on refresh. The app has no database of its own.

## 11. Extending the app

| To do this | Change |
|---|---|
| Add a tab | A render function in `views.py`, a row in `TABS` (`app.py`), the key in `PERMISSIONS` (`auth.py`) |
| Add an AI provider | `_PROVIDERS` in `config.py` |
| Add a forecasting model | `MODELS` and `_predict` in `analytics.py` |
| Add a cleaning step | `propose_cleaning` and `apply_cleaning` in `analytics.py` |
| Add a report section | `reports.py` and `_report_items` in `views.py` |
