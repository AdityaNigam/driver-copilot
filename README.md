# Driver Copilot

A voice copilot for ride-hail drivers on Google Cloud. A driver asks, hands-free:

- **"Where should I head now?"** → demand forecast + location → ranked nearby zones
- **"What are the airport pickup rules?"** → retrieval over official NYC TLC rules
- **"How did my shift go?"** → computed shift stats → a short, validated spoken summary

Built on public NYC taxi data. A personal project: no company data or code.

## Architecture

```mermaid
flowchart LR
  D[Driver: voice in browser] -->|speech-to-text| API[FastAPI on Cloud Run]
  API --> A[ReAct agent<br/>Gemini Helium function calling<br/>max 8 turns]
  A --> T1[forecast_demand]
  A --> T2[best_zones_near]
  A --> T3[search_rules]
  T1 & T2 -->|parameterised SQL| BQ[(BigQuery<br/>zone_forecast<br/>zones)]
  BQ -. precomputed by .-> M[BigQuery ML<br/>boosted trees on weekly lags<br/>+ conformal 80% ranges]
  T3 --> R[In-memory vector index<br/>Vertex AI embeddings<br/>TLC rules PDFs]
  API --> S[Shift summary<br/>code computes → Gemini phrases<br/>JSON schema → validator]
  API -->|answer + glance card| D
```

**Principles:** code and SQL compute every number, and the LLM only chooses tools and phrases answers. Agents are used only where the path is unknown (the "where/what" questions). The shift summary is a fixed workflow. Voice makes brevity and latency first-class requirements.

## Repository

| Path | What |
|---|---|
| `sql/01_tables.sql` | Zones (with centroids) and zero-filled pickups per zone per hour, Jan–Mar 2022 |
| `sql/02_model.sql` | One ARIMA_PLUS model across all zones; the last week is held out |
| `sql/03_forecast.sql` | Forecast saved to a table that the tools read |
| `sql/04_evaluate.sql` | Holdout error vs. a "same hour last week" baseline, plus interval coverage |
| `sql/05_boosted_tree.sql` | After ARIMA lost to the baseline: a direct boosted-tree model on lag features (all ≥ 1 week old) with conformal 80% ranges; replaces `zone_forecast` |
| `sql/05_linear.sql` | Fallback: same features with linear regression (~1–3 min vs. 22 min for boosted trees). Not used. |
| `sql/06_compare.sql` | Naive vs. ARIMA vs. boosted trees on the holdout week: WAPE, MAE, bias, coverage |
| `app/agent.py` | Hand-written ReAct loop, parallel tool calls, errors returned to the model, deterministic glance card |
| `app/tools.py` | Typed tools → parameterised BigQuery SQL; fuzzy zone-name matching |
| `app/rag.py`, `scripts/build_index.py` | Paragraph-aware chunking, Vertex AI embeddings, exact cosine search |
| `app/shift_summary.py` | Computed stats → JSON-schema output → number validator → fallback |
| `app/main.py`, `app/static/index.html` | API and the voice page |
| `evals/` | 10 reference questions: right tool, right arguments, grounded numbers, latency |

## Run it

```bash
# 0. Prerequisites: gcloud CLI, Python 3.11+, a GCP project with billing
gcloud auth login && gcloud auth application-default login
export PROJECT_ID=your-project-id
export MODEL=gemini-helium   # fast, tool-use-optimised tier (see Model Garden)
# Embeddings use gemini-embedding-001 on us-central1 (EMBEDDING_LOCATION); it isn't on the global endpoint
./scripts/setup.sh                              # APIs, US dataset, service account

python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m scripts.smoke_test                    # Gemini, embeddings, BigQuery all reachable

# 1. Data and model (BigQuery)
bq query --use_legacy_sql=false --location=US < sql/01_tables.sql
bq query --use_legacy_sql=false --location=US < sql/02_model.sql     # ~10-20 min
bq query --use_legacy_sql=false --location=US < sql/03_forecast.sql
bq query --use_legacy_sql=false --location=US < sql/04_evaluate.sql
bq query --use_legacy_sql=false --location=US < sql/05_boosted_tree.sql   # a few minutes
bq query --use_legacy_sql=false --location=US < sql/06_compare.sql

# 2. Rules index: put NYC TLC rules PDFs in data/rules/, then
python -m scripts.build_index

# 3. Try it
python -m app.agent "Where should I head now?"
uvicorn app.main:app --reload                   # open http://localhost:8000 in Chrome
python -m evals.run_evals

# 4. Deploy
./scripts/deploy.sh
```

**Windows (PowerShell):** use `$env:PROJECT_ID = "..."` instead of `export`, `.\scripts\setup.ps1` and `.\scripts\deploy.ps1` instead of the `.sh` scripts, `.\scripts\run_sql.ps1 sql\01_tables.sql` instead of `bq query ... < file`, and `.venv\Scripts\Activate.ps1` to activate the virtual environment.

The demo runs on a simulated clock (**Fri 25 Mar 2022, 17:00**, set by `DEMO_NOW`), inside the holdout week the model never saw.

## Results

| Metric | Value |
|---|---|
| Holdout WAPE: seasonal naive | 0.160 |
| Holdout WAPE: ARIMA_PLUS | 0.304 (lost to the baseline: bias +8.37, over-extrapolated the rising trend) |
| Holdout WAPE: **boosted trees + conformal ranges** | **0.134** (16% better than baseline; MAE 8.87; 80% coverage 0.786) |
| Zones modelled | 75 (average ≥ 1 pickup/hour) |
| Agent: right tool / right arguments / grounded numbers | 10/10 · 10/10 · 10/10 |
| Shift summary validator | all figures verified against computed stats |
| Rules retrieval | 160 chunks from TLC Chapter 80; top passages on §80-20 for refusal questions (similarity ~0.76) |
| End-to-end latency (local, 10 questions) | median 8.1 s, max 12.6 s |

## Known limitations

- Yellow-taxi pickups stand in for private-hire demand.
- The shift is synthetic: public data has no driver IDs.
- Voice uses the browser's built-in speech APIs (best in Chrome).
- The eval set is small (10 questions). 10/10 means it is too easy, not that the agent is perfect: next it needs ambiguous zones, misheard names, out-of-scope questions and prompt-injection attempts.
- No authentication on the demo service.

## Next steps

**First: voice latency.** Measured median 8.1 s, max 12.6 s across the eval set (target under 3 s); questions needing several tool calls are slowest. Biggest win: serve the 12,600-row forecast from memory or a key-value store instead of a BigQuery round trip per tool call; then cap model thinking and stream the answer.

Tips grounded in the forecast, not just shift history (today's tip recommends the most common pickup zone, which is correlation, not demand) · larger evals running in CI · a natural voice (Gemini TTS or Chirp HD voices) and Chirp speech-to-text with phrase hints for zone names · router vs. agentic RAG comparison · Uber/Lyft for-hire data · boosted-tree forecasts with weather and events · learning each driver's preferred answer length · tools as an MCP server · streaming responses · Terraform and a Vertex AI pipeline for retraining and monitoring.
