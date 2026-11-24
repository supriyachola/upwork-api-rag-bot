"""Upwork API Copilot: metadata-aware hybrid RAG with optional cross-encoder reranking."""
from __future__ import annotations
import json, os, pickle, time
from pathlib import Path
from functools import lru_cache
from typing import Any
import fitz
import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from google import genai
from google.genai import types
from retrieval import BM25Index, hybrid_retrieve
from sanitization import redact_sensitive_data

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "20"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "true").lower() == "true"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
FAISS_INDEX_PATH = BASE_DIR / "faiss_index.bin"
CHUNKS_CACHE_PATH = BASE_DIR / "chunks_cache.pkl"
METADATA_PATH = BASE_DIR / "chunk_metadata.json"
SYSTEM_PROMPT = """You are an API developer support specialist. Answer only from supplied documentation and supplied diagnostic evidence. Clearly distinguish documented facts from hypotheses. If evidence is insufficient, say so and ask for sanitized missing details. Never request or expose secrets, access tokens, client secrets, passwords, or private user data. Provide concise steps and cite source page/section labels supplied in context."""


def _paragraph_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Split at paragraph/sentence boundaries where possible, with bounded overlap."""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    out, current = [], ""
    for para in paras:
        if len(para) > size:
            if current: out.append(current); current = ""
            start = 0
            while start < len(para):
                end = min(start + size, len(para))
                if end < len(para):
                    boundary = max(para.rfind(". ", start, end), para.rfind("; ", start, end), para.rfind(" ", start, end))
                    if boundary > start + size // 2: end = boundary + 1
                piece = para[start:end].strip()
                if piece: out.append(piece)
                if end >= len(para): break
                start = max(start + 1, end - overlap)
            continue
        candidate = f"{current}\n{para}".strip() if current else para
        if len(candidate) <= size: current = candidate
        else:
            if current: out.append(current)
            tail = current[-overlap:] if current else ""
            current = f"{tail}\n{para}".strip()
    if current: out.append(current)
    return out


def load_pdf_pages(pdf_path: str) -> list[dict[str, Any]]:
    pages = []
    with fitz.open(pdf_path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_no, "text": text})
    return pages


def build_chunks_with_metadata(pages: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    chunks, metadata = [], []
    for item in pages:
        for part_no, chunk in enumerate(_paragraph_chunks(item["text"], CHUNK_SIZE, CHUNK_OVERLAP), start=1):
            chunks.append(chunk)
            # Lightweight heading inference; exact section extraction can be improved for each provider.
            lines = [x.strip() for x in chunk.splitlines() if x.strip()]
            heading = next((x for x in lines if len(x) < 110 and (x.endswith(":") or x.istitle())), "Page content")
            metadata.append({"source": "upwork_api.pdf", "page": item["page"], "section": heading[:160], "chunk": part_no})
    return chunks, metadata


def load_embedding_model():
    return SentenceTransformer(EMBED_MODEL)


def build_faiss_index(chunks: list[str], embed_model):
    vectors = np.asarray(embed_model.encode(chunks, show_progress_bar=True, convert_to_numpy=True), dtype=np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    with open(CHUNKS_CACHE_PATH, "wb") as f: pickle.dump(chunks, f)
    return index, chunks


def load_faiss_index():
    if FAISS_INDEX_PATH.exists() and CHUNKS_CACHE_PATH.exists():
        with open(CHUNKS_CACHE_PATH, "rb") as f: chunks = pickle.load(f)
        return faiss.read_index(str(FAISS_INDEX_PATH)), chunks
    return None, None

@lru_cache(maxsize=4)
def _bm25(corpus: tuple[str, ...]): return BM25Index(corpus)

@lru_cache(maxsize=1)
def _cross_encoder(): return CrossEncoder(RERANK_MODEL)


def retrieve_hybrid_results(query: str, embed_model, index, chunks: list[str], top_k: int = TOP_K, metadata=None, rerank: bool | None = None) -> list[dict]:
    if not query.strip() or not chunks: return []
    candidate_k = min(max(CANDIDATE_K, top_k), len(chunks))
    qv = np.asarray(embed_model.encode([query], convert_to_numpy=True), dtype=np.float32)
    faiss.normalize_L2(qv)
    _, dense_ids = index.search(qv, candidate_k)
    dense_ids = [int(i) for i in dense_ids[0] if 0 <= int(i) < len(chunks)]
    fused = hybrid_retrieve(query, chunks, dense_ids, top_k=candidate_k, lexical_candidate_k=candidate_k, bm25_index=_bm25(tuple(chunks)))
    results = [r.as_dict() for r in fused]
    use_rerank = ENABLE_RERANKER if rerank is None else rerank
    if use_rerank and results:
        try:
            scores = _cross_encoder().predict([(query, r["text"]) for r in results])
            for r, score in zip(results, scores): r["rerank_score"] = float(score)
            results.sort(key=lambda r: r["rerank_score"], reverse=True)
        except Exception as exc:
            # Retrieval remains usable if the optional reranker cannot load.
            for r in results: r["reranker_warning"] = str(exc)
    results = results[:top_k]
    for r in results:
        r["metadata"] = (metadata or [{}] * len(chunks))[r["index"]] if r["index"] < len(metadata or []) else {"source":"upwork_api.pdf","page":None,"section":"Unknown"}
    return results


from routing import route_query


def call_llm(query: str, context_chunks: list[dict] | list[str], specialist: str = "documentation_specialist") -> tuple[str, float]:
    context_parts = []
    for i, item in enumerate(context_chunks, 1):
        if isinstance(item, dict):
            meta = item.get("metadata", {})
            label = f"[Source {i}: {meta.get('source','Upwork API documentation')}, page {meta.get('page','unknown')}, section {meta.get('section','unknown')}]"
            body = item["text"]
        else: label, body = f"[Source {i}]", item
        context_parts.append(f"{label}\n{body}")
    context = "\n\n---\n\n".join(context_parts)
    safe_query = redact_sensitive_data(query)
    prompt = f"Specialist workflow: {specialist}.\nUse only the evidence below. Give likely causes as hypotheses, not certainties.\n\nDOCUMENTATION / EVIDENCE:\n{context}\n\nDEVELOPER QUESTION:\n{safe_query}"
    start = time.perf_counter()
    provider = LLM_PROVIDER
    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY")
        if not key: raise ValueError("GEMINI_API_KEY is missing. Add it to .env.")
        client = genai.Client(api_key=key)
        response = client.models.generate_content(model=LLM_MODEL, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.1, max_output_tokens=1200))
        answer = response.text or "The model returned an empty response."
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Configure 'gemini'.")
    # Deterministic source list: these references are derived from retrieved metadata.
    source_lines = []
    for i, item in enumerate(context_chunks, 1):
        if isinstance(item, dict):
            meta = item.get("metadata", {})
            source_lines.append(f"- [Source {i}] {meta.get('source', 'Upwork API documentation')}, page {meta.get('page', 'unknown')}, section: {meta.get('section', 'unknown')}")
    if source_lines:
        answer = answer.rstrip() + "\n\n**Retrieved sources**\n" + "\n".join(source_lines)
    return answer, time.perf_counter() - start


def answer_query(query: str, embed_model, index, chunks: list[str], metadata=None, rerank=None) -> dict:
    specialist = route_query(query)
    results = retrieve_hybrid_results(query, embed_model, index, chunks, metadata=metadata, rerank=rerank)
    if not results:
        return {"answer":"I could not find relevant evidence in the indexed documentation.","sources":[],"retrieval":[],"latency":0.0,"specialist":specialist}
    answer, latency = call_llm(query, results, specialist)
    return {"answer":answer,"sources":[r["text"] for r in results],"retrieval":results,"latency":latency,"specialist":specialist}


def initialise(pdf_path: str | None = None, force_rebuild: bool = False):
    global CHUNK_METADATA
    if pdf_path is None: pdf_path = str(BASE_DIR / "data" / "upwork_api.pdf")
    embed_model = load_embedding_model()
    if not force_rebuild and FAISS_INDEX_PATH.exists() and CHUNKS_CACHE_PATH.exists() and METADATA_PATH.exists():
        with open(CHUNKS_CACHE_PATH, "rb") as f: chunks = pickle.load(f)
        with open(METADATA_PATH, encoding="utf-8") as f: CHUNK_METADATA[:] = json.load(f)
        index = faiss.read_index(str(FAISS_INDEX_PATH))
        if len(chunks) == index.ntotal == len(CHUNK_METADATA): return embed_model, index, chunks
    pages = load_pdf_pages(pdf_path)
    chunks, new_metadata = build_chunks_with_metadata(pages)
    CHUNK_METADATA[:] = new_metadata
    index, chunks = build_faiss_index(chunks, embed_model)
    METADATA_PATH.write_text(json.dumps(CHUNK_METADATA, indent=2), encoding="utf-8")
    return embed_model, index, chunks

CHUNK_METADATA: list[dict] = []
