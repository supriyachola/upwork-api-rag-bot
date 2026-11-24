# AI-Powered API Developer Copilot — Upwork API MVP

This is an upgraded prototype based on the supplied Upwork API RAG project. It preserves the existing BM25 + FAISS + RRF retrieval implementation and adds metadata-aware PDF chunking, optional cross-encoder reranking, specialist intent routing, Gemini provider integration, a FastAPI interface, a Streamlit workspace, a starter evaluation set, and OpenAPI specification comparison.

## Features implemented

- **Document ingestion:** extracts PDF text page by page with PyMuPDF.
- **Structure-aware chunking:** chunks paragraphs and long text near sentence/word boundaries; stores source filename, page, section heuristic, and chunk number.
- **Hybrid retrieval:** BM25 keyword retrieval + normalized FAISS dense retrieval + Reciprocal Rank Fusion.
- **Reranking:** optional local `cross-encoder/ms-marco-MiniLM-L-6-v2`; disable with `ENABLE_RERANKER=false` if download/resources are unavailable.
- **Specialist routing:** deterministic baseline routing for OAuth, rate limits, webhooks, API changes, errors, API exploration, and general documentation.
- **LLM:** Gemini through `google-genai`, configured using environment variables.
- **Citations:** answer includes a deterministic retrieved-source list with PDF page and section metadata. This is source traceability, not a guarantee that every individual generated claim is entailed by its citation.
- **FastAPI:** `GET /health` and `POST /v1/ask` for integrations.
- **OpenAPI diff:** detects removed endpoints/methods/parameters, newly required parameters, removed response codes, and added endpoints.
- **Evaluation:** starter golden questions plus Recall@5 and MRR@5 retrieval metrics.

## Not yet implemented (important boundaries)

This is a functional MVP, not the entire enterprise platform in the concept diagram. The API Explorer currently classifies and explains API requests; it does **not** execute live Upwork API calls. OAuth troubleshooting is documentation-grounded and does not connect to a user's Upwork account. No live API monitoring, webhook ingestion, automatic remediation, multi-tenant auth, production-grade session memory, or claim-level citation entailment model is included. The OpenAPI comparator is a useful baseline, not a complete semantic compatibility analyzer. RAGAS integration is not wired into the default test command; the included evaluation uses custom retrieval metrics.

## Setup (Windows PowerShell)

```powershell
# Open this folder in VS Code / terminal
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Add your Gemini key to `.env`:

```env
GEMINI_API_KEY=your_actual_key
```

Generate a separate API access token and set it in the same file:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

```env
API_ACCESS_TOKEN=your_generated_api_access_token
```

The FastAPI `/v1/ask` endpoint requires this value in the `X-API-Key` request header. If it is unset, the endpoint fails closed with HTTP 503. The Streamlit UI does not use this API authentication setting. Never share or commit `.env`. Do not paste real OAuth tokens, client secrets, or private customer data into the assistant; common credential formats are redacted before sending a question to Gemini, but redaction cannot guarantee detection of every secret.

## Run Streamlit

```powershell
streamlit run app.py
```

First run downloads the embedding model and, if reranking is enabled, the cross-encoder model. It also builds a local FAISS index and `chunk_metadata.json`. The included PDF is in `data/upwork_api.pdf`.

## Run FastAPI

```powershell
uvicorn api:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

Example request:

```powershell
$body = @{ question = "Why am I getting 401 Unauthorized?" } | ConvertTo-Json
$headers = @{ "X-API-Key" = "your_generated_api_access_token" }
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/ask -Method Post -ContentType "application/json" -Headers $headers -Body $body
```

## Tests and evaluation

```powershell
pytest -q
python evaluate.py
```

The evaluation question/page labels are starter annotations and should be reviewed by a human. Compare Recall@5/MRR@5 with reranking enabled and disabled before claiming improvements.

## API specification change detection

Provide two OpenAPI JSON files (or YAML files with PyYAML installed):

```powershell
python openapi_diff.py old_openapi.json new_openapi.json
```

## Architecture

Developer UI / integrations → FastAPI → query specialist router → hybrid retrieval (BM25 + FAISS) → RRF → cross-encoder reranker → context assembly → Gemini → retrieved-source list → evaluation/logging.

The specialist router is currently a transparent rule-based baseline. A model-based classifier or LangGraph orchestration can be introduced after the baseline is evaluated.
