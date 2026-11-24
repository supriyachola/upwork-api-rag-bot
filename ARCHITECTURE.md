# Architecture and real-world integration

## Request path
1. A developer asks a question through Streamlit, an IDE plugin, Slack bot, or an internal portal.
2. The FastAPI `/v1/ask` endpoint accepts the question.
3. The query router selects a specialist intent (OAuth, rate limit, webhook, API change, error, API explorer, or documentation).
4. BM25 finds exact identifiers while FAISS finds semantic matches.
5. RRF combines rankings; a local cross-encoder reranks the candidate passages.
6. Context is sent to Gemini with instructions to distinguish evidence from hypotheses.
7. The response includes a deterministic list of source pages/sections.
8. Evaluation tracks retrieval metrics against a golden dataset.

## Integration points
- **Documentation portal:** call `POST /v1/ask` from an embedded support widget.
- **VS Code extension:** send selected error text and sanitized context to `/v1/ask`.
- **Slack/Teams bot:** forward developer questions to the endpoint and return answer plus citations.
- **Postman collection helper:** send sanitized request/response details for explanation; live execution is not part of this MVP.
- **CI pipeline:** run `openapi_diff.py` on old/new OpenAPI specs and fail or warn based on severity policy.

## Security requirements before real customer use
- Authenticate API clients and enforce per-tenant authorization.
- Redact tokens, secrets, cookies, and personal data before logging or LLM calls.
- Never store raw credentials in prompts, vector stores, traces, or analytics.
- Add request quotas, audit logs, secret management, and retention controls.
- Keep live API execution behind explicit allowlists, scoped credentials, and human approval.
