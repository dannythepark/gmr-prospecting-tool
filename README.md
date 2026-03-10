# GMR AI Prospecting Tool

AI-powered music licensing prospect identification and scoring pipeline, built on the Databricks platform.

## What It Does

This tool automates the process of identifying businesses that need a GMR (Global Music Rights) performance license. It uses a multi-stage AI pipeline to:

1. **Enrich** — Gather data from Google Places, Google Search, and website analysis (4 parallel agents)
2. **Pre-filter** — Deterministically reject businesses that can't need a music license (dentists, banks, etc.)
3. **Classify** — LLM gate: "Does this business publicly play music?" with evidence
4. **Score** — LLM scores against 8 license types with required evidence citations
5. **Verify** — Adversarial LLM review challenges over-scoring (optional, "thorough" mode)
6. **Value** — Deterministic: `rate_table[license_type] × capacity = GMR Value`

Cost: ~$0.02/business with Claude Haiku (default model).

## Architecture

Open `gmr_ai_prospecting_architecture.html` in a browser for the full architecture diagram.

**Stack:**
- **Frontend**: React + TypeScript + Tailwind CSS (Databricks App)
- **Backend**: FastAPI with SSE streaming for real-time pipeline updates
- **AI**: Databricks Foundation Model API (Claude, Llama, Gemini)
- **Data**: Delta Lake + Unity Catalog (serverless SQL warehouse)
- **Batch**: Databricks Jobs with configurable parallelism (8-32 threads)
- **Analytics**: AI/BI Genie for natural-language data exploration

## Prerequisites

- Databricks workspace with Unity Catalog enabled
- Serverless SQL warehouse
- [Databricks CLI](https://docs.databricks.com/dev-tools/cli/index.html) configured
- Google API key (Places API + Custom Search API) stored in a Databricks secrets scope
- Foundation Model API access (pay-per-token)

## Quick Start

### 1. Configure

Set your workspace connection (CLI profile, env vars, or `~/.databrickscfg`):

```bash
databricks auth login --host https://your-workspace.cloud.databricks.com
```

### 2. Deploy

```bash
# Deploy the bundle (jobs + notebooks + app)
databricks bundle deploy -t dev \
  --var="warehouse_id=YOUR_WAREHOUSE_ID" \
  --var="catalog=your_catalog" \
  --var="schema=prospecting"
```

### 3. Setup Tables

Run the setup job to create tables and seed data:

```bash
databricks bundle run gmr_setup -t dev
```

### 4. Configure Secrets

```bash
# Create a secrets scope
databricks secrets create-scope gmr-secrets

# Store your Google API key
databricks secrets put-secret gmr-secrets google-api-key --string-value "YOUR_KEY"
```

### 5. Deploy the App

```bash
cd gmr-prospecting
databricks bundle deploy -t dev --var="warehouse_id=YOUR_WAREHOUSE_ID"
```

## Configuration Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `warehouse_id` | SQL warehouse ID | *(required)* |
| `catalog` | Unity Catalog name | `gmr_demo_catalog` |
| `schema` | Schema name | `prospecting` |
| `genie_space_id` | Genie space ID for NL analytics | *(optional)* |
| `google_api_key_scope` | Secrets scope with `google-api-key` | `gmr-secrets` |

## Project Structure

```
├── databricks.yml              # DABs bundle — jobs + notebooks
├── gmr_ai_prospecting_architecture.html  # Architecture diagram
├── notebooks/
│   ├── 00_setup_tables.py      # Table creation + seed data
│   ├── 01_process_single_business.py  # Single lookup (notebook demo)
│   └── 02_batch_pipeline.py    # Production batch pipeline
└── gmr-prospecting/            # Databricks App
    ├── databricks.yml          # App bundle config
    ├── app.py                  # FastAPI entrypoint
    ├── pipeline.py             # Multi-stage AI pipeline with SSE
    ├── sql.py                  # SQL warehouse execution helper
    ├── llm.py                  # Foundation Model API wrapper
    ├── enrichment.py           # Google Places/Search/Website agents
    ├── models.py               # Pydantic models
    ├── routers/
    │   ├── prospect.py         # Single lookup + outreach email
    │   ├── batch.py            # CSV batch upload + job trigger
    │   └── genie.py            # AI/BI Genie chat
    └── frontend/               # React + TypeScript + Tailwind
        ├── src/                # Source code
        └── dist/               # Built assets (served by app)
```

## Pipeline Modes

| Mode | LLM Calls | Description |
|------|-----------|-------------|
| **fast** | 3 | Gate + Scoring only (skip website AI, contact, verification) |
| **standard** | 5 | + Website AI analysis + Contact research |
| **thorough** | 6 | + Adversarial verification |

## Available Models

All models are served via Databricks Foundation Model API (pay-per-token):

| Model | Cost/Business | Best For |
|-------|--------------|----------|
| Claude Haiku 4.5 | ~$0.02 | Production batch (default) |
| Claude Sonnet 4.5 | ~$0.06 | Higher accuracy |
| Llama 3.3 70B | ~$0.005 | Cost-sensitive batch |
| Gemini 2.5 Pro | ~$0.05 | Alternative provider |

## Frontend Modes

- **Dashboard** — Executive overview: total pipeline value, by-license breakdown, recent activity
- **Single Lookup** — Real-time SSE streaming pipeline with stage-by-stage updates
- **Batch CSV** — Upload a CSV, trigger a Databricks Job, monitor progress
- **Genie** — Natural-language analytics powered by AI/BI Genie
