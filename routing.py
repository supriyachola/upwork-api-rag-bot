def route_query(query: str) -> str:
    q = query.lower()
    if any(x in q for x in ["401", "unauthorized", "oauth", "token", "client secret", "scope"]): return "oauth_specialist"
    if any(x in q for x in ["429", "rate limit", "too many requests"]): return "rate_limit_specialist"
    if any(x in q for x in ["webhook", "event delivery", "duplicate event"]): return "webhook_specialist"
    if any(x in q for x in ["breaking change", "schema drift", "api version", "endpoint changed"]): return "api_change_specialist"
    if any(x in q for x in ["error", "failed", "failure", "500", "404", "403"]): return "error_doctor"
    if any(x in q for x in ["example request", "construct request", "endpoint", "curl"]): return "api_explorer"
    return "documentation_specialist"

