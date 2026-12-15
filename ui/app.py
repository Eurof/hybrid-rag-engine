"""Streamlit demo interface communicating with the Hybrid RAG FastAPI backend over HTTP."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = 120.0

st.set_page_config(
    page_title="Hybrid RAG Engine",
    page_icon="🔍",
    layout="wide",
)


def fetch_health(base_url: str) -> dict[str, Any] | None:
    """Fetch backend health status from FastAPI."""
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(f"{base_url}/health")
            response.raise_for_status()
            return response.json()
    except httpx.HTTPError:
        return None


def upload_document(base_url: str, filename: str, content: bytes) -> dict[str, Any]:
    """Upload a document to `POST /ingest`."""
    with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
        files = {"file": (filename, content)}
        response = client.post(f"{base_url}/ingest", files=files)
        if response.status_code >= 400:
            detail = response.json().get("detail", response.text)
            raise RuntimeError(f"Ingestion failed ({response.status_code}): {detail}")
        return response.json()


def run_query(
    base_url: str,
    query: str,
    top_k: int,
    mode: str,
    use_reranker: bool,
) -> dict[str, Any]:
    """Send a search/RAG query to `POST /query`."""
    payload = {
        "query": query,
        "top_k": top_k,
        "mode": mode,
        "use_reranker": use_reranker,
    }
    with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
        response = client.post(f"{base_url}/query", json=payload)
        if response.status_code >= 400:
            detail = response.json().get("detail", response.text)
            raise RuntimeError(f"Query failed ({response.status_code}): {detail}")
        return response.json()


def _format_score(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "—"


def main() -> None:
    """Render the Streamlit Hybrid RAG application."""
    st.title("Hybrid RAG Engine")
    st.caption(
        "Multilingual (EN / RU) hybrid search combining Dense E5 embeddings (FAISS), "
        "Sparse BM25, Reciprocal Rank Fusion, Cross-Encoder reranking, and cited LLM answers."
    )

    with st.sidebar:
        st.header("System Status")
        api_url = st.text_input("Backend API URL", value=API_BASE_URL)
        health = fetch_health(api_url)

        if health:
            st.success("API Online")
            col_a, col_b = st.columns(2)
            col_a.metric("Documents", health.get("indexed_documents", 0))
            col_b.metric("Chunks", health.get("indexed_chunks", 0))
            gen_mode = health.get("generation_mode", "retrieval_only")
            if gen_mode == "generated":
                st.info("Generation Mode: **LLM Active**")
            else:
                st.warning("Generation Mode: **retrieval_only** (no `LLM_API_KEY`)")
            st.caption(f"Embedder: `{health.get('embedding_model')}`")
            st.caption(f"Reranker: `{health.get('reranker_model')}`")
        else:
            st.error(f"Cannot reach API at `{api_url}`")

        st.divider()
        st.header("Ingest Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, Markdown, or TXT files",
            type=["pdf", "md", "markdown", "txt"],
            accept_multiple_files=True,
        )
        if st.button("Index Uploaded Files", use_container_width=True, disabled=not uploaded_files):
            for uploaded in uploaded_files or []:
                with st.spinner(f"Indexing {uploaded.name}..."):
                    try:
                        res = upload_document(api_url, uploaded.name, uploaded.getvalue())
                        st.success(
                            f"Indexed **{res['filename']}**: {res['chunks_added']} chunks "
                            f"({res['latency_ms']:.1f} ms)"
                        )
                    except Exception as exc:
                        st.error(str(exc))

        st.divider()
        st.header("Search Configuration")
        search_mode = st.radio(
            "Retrieval Mode",
            options=["hybrid", "dense", "sparse"],
            index=0,
            format_func=lambda m: {
                "hybrid": "Hybrid (Dense + Sparse RRF)",
                "dense": "Dense (multilingual-e5-small)",
                "sparse": "Sparse (BM25Okapi)",
            }[m],
        )
        use_reranker = st.checkbox("Use Cross-Encoder Reranker", value=True)
        top_k = st.slider("Top-K Passages", min_value=1, max_value=15, value=5)

    with st.form(key="query_form"):
        question = st.text_area(
            "Ask a question (English or Russian)",
            placeholder=(
                "e.g., How does Reciprocal Rank Fusion combine rankings? / Как работает RRF?"
            ),
            height=90,
        )
        submitted = st.form_submit_button("Search & Answer", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Please enter a question before submitting.")
            return

        with st.spinner("Running retrieval pipeline..."):
            try:
                result = run_query(
                    base_url=api_url,
                    query=question.strip(),
                    top_k=top_k,
                    mode=search_mode,
                    use_reranker=use_reranker,
                )
            except Exception as exc:
                st.error(str(exc))
                return

        latency = result.get("latency", {})
        st.subheader("Stage Latency")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Retrieval", f"{latency.get('retrieval_ms', 0.0):.1f} ms")
        m2.metric("Rerank", f"{latency.get('rerank_ms', 0.0):.1f} ms")
        m3.metric("Generation", f"{latency.get('generation_ms', 0.0):.1f} ms")
        m4.metric("Total", f"{latency.get('total_ms', 0.0):.1f} ms")

        st.subheader("Answer")
        if result.get("generation_mode") == "generated" and result.get("answer"):
            st.markdown(result["answer"])
        else:
            st.info(
                "Running in **retrieval_only** mode because `LLM_API_KEY` is not configured. "
                "Inspect the ranked source passages below."
            )

        sources = result.get("sources", [])
        st.subheader(f"Retrieved Passages ({len(sources)})")
        if not sources:
            st.warning("No matching passages found. Upload documents in the sidebar first.")
        else:
            for src in sources:
                page_label = f"Page {src['page']}" if src.get("page") is not None else "N/A"
                header = (
                    f"[{src['citation_id']}] {src['source']} ({page_label}, "
                    f"chunk {src['chunk_index']}) — Score: {src['score']:.4f}"
                )
                with st.expander(header, expanded=src["citation_id"] <= 2):
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric("Dense Score", _format_score(src.get("dense_score")))
                    s2.metric("Sparse (BM25)", _format_score(src.get("sparse_score")))
                    s3.metric("RRF Score", _format_score(src.get("rrf_score")))
                    s4.metric("Rerank Score", _format_score(src.get("rerank_score")))
                    st.markdown(src["text"])


if __name__ == "__main__":
    main()
