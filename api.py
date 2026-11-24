"""FastAPI interface for integrating the API Copilot into other developer tools."""
from functools import lru_cache
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field
from rag import initialise, answer_query, CHUNK_METADATA
from api_auth import require_api_key

app = FastAPI(title="API Developer Copilot", version="1.0.0", description="Evidence-grounded API documentation and troubleshooting assistant")

@lru_cache(maxsize=1)
def pipeline():
    return initialise()

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)

class AskResponse(BaseModel):
    answer: str
    specialist: str
    latency_seconds: float
    sources: list[dict]

@app.get("/health")
def health():
    return {"status":"ok", "service":"api-developer-copilot"}

@app.post("/v1/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
def ask(payload: AskRequest):
    try:
        model, index, chunks = pipeline()
        result = answer_query(payload.question, model, index, chunks, metadata=CHUNK_METADATA)
        return AskResponse(answer=result["answer"], specialist=result["specialist"], latency_seconds=result["latency"],
            sources=[{"text":r["text"], "source":r.get("metadata",{}).get("source"), "page":r.get("metadata",{}).get("page"), "section":r.get("metadata",{}).get("section"), "bm25_rank":r.get("lexical_rank"), "dense_rank":r.get("dense_rank"), "rerank_score":r.get("rerank_score")} for r in result["retrieval"]])
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Request failed: {type(exc).__name__}: {exc}")
