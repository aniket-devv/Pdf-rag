"""Streamlit interface for PDF question answering."""

import html
import os

import streamlit as st

from docqa.models import SearchResult
from docqa.pipeline import ask, build_knowledge_base, create_client

st.set_page_config(page_title="PDF Assistant", page_icon="📄", layout="centered")

STYLE = """
<style>
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.5rem; max-width: 820px; }
.app-title { font-size: 1.9rem; font-weight: 600; color: #111827; margin-bottom: 0.2rem; }
.app-subtitle { color: #6B7280; margin-bottom: 1.8rem; }
.step-card { display: flex; gap: 0.9rem; align-items: flex-start; padding: 0.9rem 1.1rem;
             border: 1px solid #E5cd E7EB; border-radius: 8px; margin-bottom: 0.7rem; background: #FAFAFC; }
.step-number { background: #4F46E5; color: #FFFFFF; border-radius: 50%; width: 1.7rem; height: 1.7rem;
               display: flex; align-items: center; justify-content: center; font-size: 0.85rem;
               font-weight: 600; flex-shrink: 0; }
.step-title { font-weight: 600; color: #111827; }
.step-text { color: #6B7280; font-size: 0.9rem; }
.source-card { border: 1px solid #E5E7EB; border-left: 3px solid #4F46E5; border-radius: 6px;
               padding: 0.7rem 0.9rem; margin-bottom: 0.6rem; background: #FAFAFC; }
.source-meta { font-size: 0.78rem; font-weight: 600; color: #4F46E5; margin-bottom: 0.3rem; }
.source-text { font-size: 0.88rem; color: #374151; line-height: 1.5; }
</style>
"""

EMPTY_STATE = """
<div class="step-card"><div class="step-number">1</div><div>
  <div class="step-title">Add your API key</div>
  <div class="step-text">Enter a Gemini API key in the sidebar. A free key is available from Google AI Studio.</div>
</div></div>
<div class="step-card"><div class="step-number">2</div><div>
  <div class="step-title">Upload and process a PDF</div>
  <div class="step-text">The document is split into sections and indexed for search.</div>
</div></div>
<div class="step-card"><div class="step-number">3</div><div>
  <div class="step-title">Ask questions</div>
  <div class="step-text">Answers are based only on the document and include page references.</div>
</div>
</div>
"""

st.markdown(STYLE, unsafe_allow_html=True)


def configured_api_key() -> str:
    """API key from the environment or Streamlit secrets, if one is set."""
    key = os.environ.get("GEMINI_API_KEY", "")
    if key:
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""


def describe_error(exc: Exception) -> str:
    if isinstance(exc, ValueError):
        return str(exc)
    return f"The request could not be completed. {str(exc)[:300]}"


def render_sources(sources: list[SearchResult]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            st.markdown(
                f'<div class="source-card">'
                f'<div class="source-meta">Page {source.chunk.page} &middot; Relevance {source.score:.2f}</div>'
                f'<div class="source-text">{html.escape(source.chunk.text)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Document")
    api_key = configured_api_key() or st.text_input(
        "Gemini API key",
        type="password",
        help="Create a free key at aistudio.google.com.",
    )
    uploaded = st.file_uploader("PDF file", type="pdf")
    process_clicked = st.button("Process document", type="primary", disabled=uploaded is None)

    if process_clicked:
        if not api_key:
            st.error("Enter your Gemini API key first.")
        else:
            progress = st.progress(0.0, text="Reading document")

            def on_progress(done: int, total: int) -> None:
                progress.progress(done / total, text=f"Indexing section {done} of {total}")

            try:
                st.session_state.kb = build_knowledge_base(
                    create_client(api_key), uploaded, uploaded.name, on_progress
                )
                st.session_state.messages = []
            except Exception as exc:
                progress.empty()
                st.error(describe_error(exc))
            else:
                progress.empty()
                st.rerun()

    kb = st.session_state.get("kb")
    if kb:
        st.divider()
        st.markdown(f"**{kb.name}**")
        pages_col, sections_col = st.columns(2)
        pages_col.metric("Pages", kb.page_count)
        sections_col.metric("Sections", len(kb.chunks))
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

# ------------------------------------------------------------------- main
st.markdown('<div class="app-title">PDF Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Ask questions about a document and get answers with page references.</div>',
    unsafe_allow_html=True,
)

kb = st.session_state.get("kb")
if kb is None:
    st.markdown(EMPTY_STATE, unsafe_allow_html=True)
    st.stop()

st.session_state.setdefault("messages", [])

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            render_sources(message["sources"])

question = st.chat_input("Ask a question about the document")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            answer, sources = "Enter your Gemini API key in the sidebar to continue.", []
        else:
            try:
                with st.spinner("Searching the document"):
                    answer, sources = ask(create_client(api_key), kb, question)
            except Exception as exc:
                answer, sources = describe_error(exc), []
        st.markdown(answer)
        if sources:
            render_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
