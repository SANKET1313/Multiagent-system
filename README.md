# LLM Cost Autopilot

**LLM Cost Autopilot** is a production-oriented MVP multi-agent LLM routing gateway built as a modular monolith with asynchronous background verification, cost/latency optimization, cross-provider failover, and an operational Streamlit analytics dashboard.

---

## Project Purpose

LLM workloads frequently over-provision frontier models for simple prompts while lacking automated quality checks when routing to cheaper models. **LLM Cost Autopilot** solves this by:

1. Extracting deterministic linguistic and structural features from every incoming prompt.
2. Classifying prompt complexity (`simple`, `moderate`, `complex`) using a scikit-learn classifier (comparing Logistic Regression and Random Forest) with a deterministic rule-based fallback.
3. Selecting the optimal model across **OpenAI**, **Anthropic**, and **Ollama** using configurable capability, cost, latency, and availability weights and hard budget/latency constraints.
4. Executing requests with exponential-backoff retries and cross-provider fallback.
5. Verifying output quality asynchronously (or synchronously when requested) and triggering bounded escalation to higher-tier models on quality failures.
6. Persisting full audit trails, agent traces, routing events, and learning feedback in SQLite via SQLAlchemy, surfaced through FastAPI metrics endpoints and a Streamlit dashboard.

---

## Architecture (Modular Monolith)

```text
POST /api/v1/completions
   │
   ▼
CoordinatorAgent
   ├─► 1. TriageAgent ──► PromptFeatureExtractor + PromptComplexityClassifier (ML + rule fallback)
   ├─► 2. RoutingAgent ─► RoutingOptimizer (config/routing.yaml + config/models.yaml + DB registry)
   ├─► 3. ExecutionAgent ► ProviderFactory (OpenAI / Anthropic / Ollama) + RetryService + Fallback
   ├─► 4. AuditService ──► SQLite (requests, routing_events, agent_traces; SHA-256 prompt_hash)
   └─► 5. VerifierAgent (BackgroundTasks or sync)
            ├─► QualityEvaluator (empty, length, JSON, required fields, task rules, optional LLM judge)
            ├─► Bounded Escalation (re-route to higher-capability model if quality fails)
            └─► LearningAgent (captures feedback & runs gated retraining)
```

---

## Role Ownership

- **AI Developer**: `app/ai/*`, `data/prompts.csv`, feature extraction, Logistic Regression vs Random Forest training & evaluation, routing optimization, quality verification rules, escalation policy, and gated retraining.
- **Backend Developer**: `app/main.py`, `app/api/*`, `app/agents/*`, `app/providers/*`, `app/models/*`, `app/repositories/*`, `app/services/*`, `app/infrastructure/*`, retry/fallback handling, auth & secret handling, Docker configuration.
- **Testing & Dashboard Engineer**: `tests/*` (unit, integration, API, mocked providers, load/regression tests) and `dashboard/*` (Streamlit analytics, filters, KPI validation).

---

## Local Setup

### 1. Create and activate a virtual environment (Python 3.11+)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your credentials and settings:

```bash
cp .env.example .env
```

Key environment variables:
- `ADMIN_API_KEY`: Protects admin routes (`POST /api/v1/models`, `PUT /api/v1/config/routing`, `POST /api/v1/classifier/retrain`) via `X-Admin-Key` or `Authorization: Bearer ...`.
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`
- `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`
- `OLLAMA_BASE_URL` (default `http://localhost:11434`)
- `DATABASE_URL` (default `sqlite:///./data/autopilot.db`)
- `STORE_RAW_PROMPTS` (default `false` — hashes prompts with SHA-256)
- `VERIFICATION_ASYNC` (default `true`)

> **Note:** The application starts cleanly even when external providers are unavailable or API keys are unset; missing ML artifacts automatically fall back to deterministic rule-based classification.

### 4. Train the initial prompt complexity classifier

```bash
python -m app.ai.training
```

This compares Logistic Regression and Random Forest on `data/prompts.csv`, records validation and 5-fold CV metrics, and serializes the winning model to `data/models/complexity_classifier.joblib` and `data/models/classifier_metadata.json`.

---

## Configuration

- **`config/models.yaml`**: Defines all models across `openai`, `anthropic`, and `ollama`, including capability scores, per-1k token input/output prices (never hardcoded in Python), expected latencies, context windows, task support, and `is_highest_tier` baseline flag.
- **`config/routing.yaml`**: Defines scoring weights (`capability`, `cost`, `latency`, `availability`), complexity tier thresholds, task requirements, default budget/latency caps, retry/fallback limits, verification thresholds, escalation caps, privacy settings, and retraining promotion gates.

Startup validation checks YAML syntax, weight positivity, and model uniqueness before serving traffic.

---

## Running the Services

### Start FastAPI Gateway

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- API Base URL: `http://localhost:8000`
- Interactive OpenAPI Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health` (`?check_providers=true` probes provider endpoints)

### Start Streamlit Dashboard

```bash
streamlit run dashboard/streamlit_app.py --server.port 8501
```

- Dashboard URL: `http://localhost:8501`

---

## API Usage Examples

### Send a completion request

```bash
curl -X POST http://localhost:8000/api/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Extract company and total from invoice Acme Corp $250 in JSON.",
    "task_type": "extraction",
    "require_json": true,
    "required_fields": ["company", "total"]
  }'
```

### Inspect request audit trail

```bash
curl http://localhost:8000/api/v1/requests/<request_id>
```

### Retrain complexity classifier (Admin protected)

```bash
curl -X POST http://localhost:8000/api/v1/classifier/retrain \
  -H "X-Admin-Key: change-me-admin-secret-key"
```

### Key Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| `GET` | `/health` | Public | DB, classifier, and provider status |
| `POST` | `/api/v1/completions` | Public | Triage, route, execute, and verify completion |
| `GET` | `/api/v1/requests/{request_id}` | Public | Full audit trail, traces, routing, verification |
| `GET` | `/api/v1/requests` | Public | Filtered request listing |
| `POST` | `/api/v1/requests/{request_id}/feedback` | Public | Submit complexity review feedback |
| `GET` | `/api/v1/models` | Public | List registered models |
| `POST` | `/api/v1/models` | Admin | Register or update a model |
| `GET` | `/api/v1/metrics/summary` | Public | KPIs, latency percentiles, distributions |
| `GET` | `/api/v1/metrics/costs` | Public | Cost breakdown and highest-tier savings |
| `GET` | `/api/v1/metrics/quality` | Public | Verification pass rate & failure reasons |
| `GET` | `/api/v1/metrics/escalations` | Public | Escalation, fallback, and error rates |
| `GET` | `/api/v1/config/routing` | Public | Active routing configuration |
| `PUT` | `/api/v1/config/routing` | Admin | Update and validate routing configuration |
| `GET` | `/api/v1/classifier/status` | Public | Classifier model status & LR vs RF metrics |
| `POST` | `/api/v1/classifier/retrain` | Admin | Retrain classifier with promotion gates |

---

## Dashboard Usage

The Streamlit dashboard (`http://localhost:8501`) provides sidebar filters (date range, provider, model, complexity, request status, verification status) and four views:

1. **Overview & Cost Analytics**: Total/successful/failed requests, cost, average/P95 latency, estimated savings vs highest-tier model, volume chart, provider/model/complexity charts, latency box plot.
2. **Quality, Escalations & Failures**: Verification pass rate, failure reasons, escalation counts/targets, fallbacks, provider error breakdown.
3. **Recent Requests & Inspector**: Filterable request table and per-request trace/routing/verification inspector.
4. **Classifier Performance**: Active model version, validation metrics, Logistic Regression vs Random Forest comparison, and confusion matrix.

---

## Testing

All automated tests use mocked provider clients (`tests/fixtures/mock_providers.py` and `httpx.MockTransport`) and never call external provider APIs.

```bash
pytest -v
```

Run with coverage:

```bash
pytest --cov=app --cov-report=term-missing
```

---

## Docker & Docker Compose

### Build and start API + Dashboard

```bash
cp .env.example .env
docker compose up --build -d
```

- FastAPI URL: `http://localhost:8000` (health check: `http://localhost:8000/health`)
- Streamlit Dashboard URL: `http://localhost:8501`
- Persistent SQLite volume: `autopilot_data` mounted at `/app/data`

Stop services:

```bash
docker compose down
```

---

## Privacy & Security Behavior

- **No hardcoded secrets**: All provider keys and admin keys are read exclusively from environment variables.
- **Prompt hashing by default**: `STORE_RAW_PROMPTS=false` and `LOG_RAW_PROMPTS=false` ensure only SHA-256 `prompt_hash` values are persisted, while structured JSON logs automatically redact sensitive keys (`api_key`, `authorization`, `token`, etc.).

---

## Known Limitations & Future Improvements

- **SQLite concurrency**: Suitable for single-instance MVP; migrate to PostgreSQL + Alembic for multi-worker deployments (`TODO` in `app/infrastructure/database.py`).
- **In-process background tasks**: Async verification currently uses FastAPI `BackgroundTasks`; move to a durable Redis/ARQ or Celery worker for crash resilience (`TODO` in `app/agents/verifier_agent.py`).
- **Static + EMA latency**: Add sliding-window P95 latency and distributed circuit breakers (`TODO` in `app/ai/routing_optimizer.py`).
- **Drift & active review**: Add PSI/KL covariate drift detection and human review workflows (`TODO` in `app/agents/learning_agent.py`).
