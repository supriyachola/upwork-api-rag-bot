"""Streamlit developer workspace for the Upwork API Copilot."""
import streamlit as st
from rag import initialise, answer_query, CHUNK_METADATA
st.set_page_config(page_title="API Developer Copilot", page_icon="🛠️", layout="wide")
st.title("🛠️ API Developer Copilot")
st.caption("Documentation intelligence · OAuth troubleshooting · Error diagnosis · Hybrid retrieval")
@st.cache_resource(show_spinner="Loading local embedding and retrieval models…")
def get_pipeline(): return initialise()
try:
    model,index,chunks=get_pipeline()
except Exception as exc:
    st.error(f"Could not initialise the document pipeline: {exc}"); st.stop()
with st.sidebar:
    st.subheader("Try an example")
    examples=["How long is an OAuth access token valid for?","What does HTTP 401 mean for OAuth?","What is X-Upwork-API-TenantId used for?","How do I refresh an access token?","Can Client Credentials Grant be used by every account?"]
    chosen=st.radio("Example questions",examples)
    rerank=st.toggle("Enable cross-encoder reranking", value=True)
    st.caption("First reranker use may download a model (~90 MB).")
question=st.text_area("Describe your API problem",placeholder="Example: My request returns 401 Unauthorized. What should I check?",height=110)
if st.button("Diagnose / Ask",type="primary"):
    q=question.strip() or chosen
    try:
        with st.spinner("Classifying, retrieving evidence, reranking and generating…"):
            result=answer_query(q,model,index,chunks,metadata=CHUNK_METADATA,rerank=rerank)
        st.session_state["last_result"]=result
    except Exception as exc: st.error(f"Request failed: {exc}")
if st.session_state.get("last_result"):
    r=st.session_state["last_result"]
    st.subheader("Specialist workflow: "+r["specialist"].replace("_"," ").title())
    st.markdown(r["answer"])
    a,b,c=st.columns(3); a.metric("Generation latency",f"{r['latency']:.2f}s"); b.metric("Sources",len(r["sources"])); c.metric("Retrieved",len(r["retrieval"]))
    st.subheader("Evidence and citations")
    for i,item in enumerate(r["retrieval"],1):
        m=item.get("metadata",{})
        with st.expander(f"Source {i} · page {m.get('page','?')} · {m.get('section','')}",expanded=i==1):
            st.caption(f"BM25 rank: {item.get('lexical_rank')} · Dense rank: {item.get('dense_rank')} · Rerank score: {item.get('rerank_score','not run')}")
            st.write(item["text"])
            if item.get("reranker_warning"): st.warning("Reranker unavailable; showing RRF order: "+item["reranker_warning"])
st.divider(); st.caption("Prototype: never paste access tokens, client secrets, passwords, or personal data into this workspace.")
