# ── Streamlit Cloud SQLite Fix (MUST BE FIRST) ────────────────────────────────
import sys
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import streamlit.components.v1 as components
import os
import html
import chromadb
import re            # ← P2: domain validation
import json
import time
from dotenv import load_dotenv
from typing import List, Optional
from typing_extensions import TypedDict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_tavily import TavilySearch
from langchain_core.documents import Document
from langgraph.graph import START, END, StateGraph

from utils.config import DEFAULT_MODEL, SUPPORTED_MODELS
from utils.rag_components import invoke_with_fallback
from utils.ui_theme import (
    CUSTOM_CSS,
    brand_mark_svg,
    build_action_bar_html,
    build_langgraph_svg,
    render_evidence_cards_html,
    svg_icon,
)


from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION — must be FIRST Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
favicon = Image.open(os.path.join(os.path.dirname(__file__), "favicon.png"))
st.set_page_config(
    page_title="NeuralRAG · Intelligent Research Agent",
    page_icon=favicon,
    layout="wide",
    initial_sidebar_state="expanded",
)
# Load environment variables from the parent directory of this script's directory if it exists, otherwise fall back to CWD.
_script_dir = os.path.dirname(os.path.abspath(__file__))
_possible_dotenv = os.path.join(os.path.dirname(_script_dir), ".env")
if os.path.exists(_possible_dotenv):
    load_dotenv(_possible_dotenv)
else:
    load_dotenv()

# Bridge Streamlit Cloud st.secrets into os.environ when present
try:
    for _secret_key in ("GROQ_API_KEY", "TAVILY_API_KEY", "DEFAULT_MODEL"):
        if not os.getenv(_secret_key) and _secret_key in st.secrets:
            os.environ[_secret_key] = str(st.secrets[_secret_key])
except Exception:
    pass


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
CHUNK_SIZE          = 1000
CHUNK_OVERLAP       = 200
LLM_MODEL_ID        = DEFAULT_MODEL
RETRIEVAL_K         = 3
RETRIEVAL_THRESHOLD = 0.1
HISTORY_WINDOW      = 5
WEB_MAX_RESULTS     = 3

# ── P2: Domain validation regex ──────────────────────────────────────────────
_DOMAIN_RE = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$"
)

# ── SUMMARIZATION: intent-detection patterns ──────────────────────────────────
# Matches summary-style queries so they bypass chunk retrieval and use full-doc pipeline.
_SUMMARY_INTENT_RE = re.compile(
    r"\b("
    r"summar(?:ize|ise|y|ies|ization|isation)|"
    r"overview|"
    r"give\s+(?:me\s+)?(?:a\s+)?(?:brief\s+|quick\s+|short\s+)?(?:overview|summary|intro(?:duction)?)|"
    r"what\s+is\s+this\s+(?:pdf|document|file|report|paper)\s+about|"
    r"what(?:'s|\s+is)\s+(?:the\s+)?(?:document|pdf|file|report|paper)\s+about|"
    r"explain\s+(?:this\s+)?(?:document|pdf|file|report|paper)|"
    r"describe\s+(?:this\s+)?(?:document|pdf|file|report|paper)|"
    r"(?:tell|explain)\s+me\s+(?:about\s+)?this\s+(?:document|pdf|file|report|paper)|"
    r"what\s+(?:does\s+)?this\s+(?:document|pdf|file|report)\s+(?:say|cover|contain|discuss)|"
    r"summarize\s+(?:the\s+)?project|"
    r"project\s+summar(?:y|ize)|"
    r"document\s+summar(?:y|ize)|"
    r"full\s+summar(?:y|ize)|"
    r"complete\s+summar(?:y|ize)"
    r")\b",
    re.IGNORECASE,
)


def is_summary_intent(question: str) -> bool:
    """Return True when the question is a document-summarization request."""
    return bool(_SUMMARY_INTENT_RE.search(question))


# ─────────────────────────────────────────────────────────────────────────────
# P5 — WORKSPACE-READY PATH HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_knowledge_base_dir(workspace: Optional[str] = None) -> str:
    base = os.path.join(_script_dir, "knowledge-base")
    if workspace:
        return os.path.join(base, workspace)
    return base


def get_persist_directory(workspace: Optional[str] = None) -> str:
    base = os.path.join(_script_dir, "chroma_db")
    if workspace:
        return os.path.join(base, workspace)
    return base


def get_trusted_sources_file(workspace: Optional[str] = None) -> str:
    if workspace:
        ts_dir = os.path.join(_script_dir, "trusted_sources")
        os.makedirs(ts_dir, exist_ok=True)
        return os.path.join(ts_dir, f"{workspace}.json")
    return os.path.join(_script_dir, "trusted_sources.json")


KNOWLEDGE_BASE_DIR   = get_knowledge_base_dir()
PERSIST_DIRECTORY    = get_persist_directory()
TRUSTED_SOURCES_FILE = get_trusted_sources_file()


# ─────────────────────────────────────────────────────────────────────────────
# TRUSTED-SOURCES HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_trusted_sources(workspace: Optional[str] = None) -> List[str]:
    path = get_trusted_sources_file(workspace)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data.get("trusted_sources", [])
    except (json.JSONDecodeError, OSError):
        return []


def save_trusted_sources(domains: List[str], workspace: Optional[str] = None) -> None:
    path = get_trusted_sources_file(workspace)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"trusted_sources": domains}, fh, indent=2)


def domain_from_url(url: str) -> str:
    stripped = url.replace("https://", "").replace("http://", "").replace("www.", "")
    return stripped.split("/")[0].split("?")[0].lower()


# ─────────────────────────────────────────────────────────────────────────────
# P1 — ENFORCE TRUST POLICY
# ─────────────────────────────────────────────────────────────────────────────

def is_trusted(url: str, trusted_domains: List[str]) -> bool:
    if not trusted_domains:
        return False
    d = domain_from_url(url)
    return any(d == td.lower() or d.endswith("." + td.lower()) for td in trusted_domains)


# ─────────────────────────────────────────────────────────────────────────────
# P2 — DOMAIN VALIDATION HELPER
# ─────────────────────────────────────────────────────────────────────────────

def validate_domain(raw: str) -> tuple[bool, str]:
    clean = (
        raw.strip()
        .lower()
        .replace("https://", "")
        .replace("http://", "")
        .replace("www.", "")
        .split("/")[0]
        .split("?")[0]
        .split(":")[0]
    )
    if not clean:
        return False, "Domain cannot be empty."
    if not _DOMAIN_RE.match(clean):
        return False, (
            f"'{clean}' is not a valid domain. "
            "Enter a bare domain like **who.int** or **arxiv.org** — "
            "no schemes, paths, or single words."
        )
    return True, clean


# ─────────────────────────────────────────────────────────────────────────────
# PDF UPLOAD HELPER
# ─────────────────────────────────────────────────────────────────────────────

def save_uploaded_pdfs(uploaded_files, workspace: Optional[str] = None) -> List[str]:
    kb_dir = get_knowledge_base_dir(workspace)
    os.makedirs(kb_dir, exist_ok=True)
    saved = []
    for uf in uploaded_files:
        dest = os.path.join(kb_dir, uf.name)
        with open(dest, "wb") as fh:
            fh.write(uf.getbuffer())
        saved.append(uf.name)
    return saved


# ─────────────────────────────────────────────────────────────────────────────
# UNCHANGED HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_source_label(document: Document) -> str:
    source = document.metadata.get("source")
    title  = document.metadata.get("title")
    page   = document.metadata.get("page")

    if source and isinstance(source, str) and source.startswith(("http://", "https://")):
        if title:
            label = f"Web: {title} ({source})"
        else:
            label = f"Web: {source}"
    else:
        filename = os.path.basename(str(source)) if source else "uploaded document"
        if page is not None:
            label = f"PDF: {filename} (page {int(page) + 1})"
        else:
            label = f"PDF: {filename}"

    return label


def _build_source_summary(documents: List[Document]) -> List[str]:
    seen_sources = []
    for document in documents:
        label = _normalize_source_label(document)
        if label not in seen_sources:
            seen_sources.append(label)
    return seen_sources


def _format_history(history: List[dict]) -> str:
    if not history:
        return "No prior conversation."
    formatted_turns = []
    for message in history[-HISTORY_WINDOW:]:
        role    = message.get("role", "user").capitalize()
        content = message.get("content", "").strip()
        if content:
            formatted_turns.append(f"{role}: {content}")
    return "\n".join(formatted_turns) if formatted_turns else "No prior conversation."


def _friendly_model_error_message(error: Exception) -> str:
    message = str(error).lower()
    if any(signal in message for signal in ("429", "rate limit", "rate_limit_exceeded", "tokens per day", "quota")):
        return (
            "The selected model is temporarily rate-limited. Please retry in a bit or switch to another model from the sidebar."
        )
    return "The language model is currently unavailable. Please try again later."


# ─────────────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM THEME
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)



# ─────────────────────────────────────────────────────────────────────────────
# BACKEND FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def _release_chroma_handles():
    """Clear Streamlit resource caches and ChromaDB's internal system cache."""
    import gc
    try:
        st.cache_resource.clear()
    except Exception:
        pass
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    gc.collect()


def ingest_pdfs_into_vectordb(workspace: Optional[str] = None):
    """(Re-)build ChromaDB from scratch using every PDF in the knowledge-base dir."""
    import shutil

    kb_dir   = get_knowledge_base_dir(workspace)
    persist  = get_persist_directory(workspace)

    documents = []
    if not os.path.exists(kb_dir):
        return 0
    for file_name in os.listdir(kb_dir):
        if file_name.lower().endswith(".pdf"):
            file_path = os.path.join(kb_dir, file_name)
            try:
                loader        = PyPDFLoader(file_path)
                pdf_documents = loader.load()
                for document in pdf_documents:
                    document.metadata["source"]   = file_name
                    document.metadata["filename"] = file_name
                documents.extend(pdf_documents)
            except Exception as e:
                st.warning(f"Error loading {file_path}: {e}")
    if not documents:
        return 0

    _release_chroma_handles()

    if os.path.exists(persist):
        try:
            shutil.rmtree(persist)
        except Exception as e:
            print(f"[ingest_pdfs_into_vectordb] Could not remove directory {persist}: {e}. Will clear collection instead.")

    os.makedirs(persist, exist_ok=True)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    texts         = text_splitter.split_documents(documents)
    embeddings    = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    client        = chromadb.PersistentClient(path=persist)
    try:
        client.delete_collection("langchain")
    except Exception:
        pass
    vectorstore   = Chroma.from_documents(texts, embeddings, client=client)
    return len(documents)


@st.cache_resource
def get_vectorstore():
    sqlite_path = os.path.join(PERSIST_DIRECTORY, "chroma.sqlite3")
    if not os.path.exists(PERSIST_DIRECTORY) or not os.path.exists(sqlite_path):
        return None
    try:
        embeddings  = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        client      = chromadb.PersistentClient(path=PERSIST_DIRECTORY)
        vectorstore = Chroma(client=client, embedding_function=embeddings)
        # Verify the underlying SQLite collection is actually readable.
        _ = vectorstore._collection.count()
        return vectorstore
    except Exception as e:
        print(f"[get_vectorstore] Error loading vector store: {e}")
        return None


@st.cache_resource
def create_retriever():
    vectorstore = get_vectorstore()
    if vectorstore is None:
        return None
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})


# ─────────────────────────────────────────────────────────────────────────────
# FULL-DOCUMENT LOADER (used by summarize_node)
# ─────────────────────────────────────────────────────────────────────────────

def load_all_pdf_pages(workspace: Optional[str] = None) -> dict[str, List[Document]]:
    """Load every page of every PDF directly from disk (bypasses vectorstore).

    Returns a dict mapping filename → list of Document (one per page).
    This gives summarize_node the entire document content, not just top-k chunks.
    """
    kb_dir = get_knowledge_base_dir(workspace)
    pdf_map: dict[str, List[Document]] = {}
    if not os.path.exists(kb_dir):
        return pdf_map
    for file_name in sorted(os.listdir(kb_dir)):
        if not file_name.lower().endswith(".pdf"):
            continue
        file_path = os.path.join(kb_dir, file_name)
        try:
            loader = PyPDFLoader(file_path)
            pages  = loader.load()
            for doc in pages:
                doc.metadata["source"]   = file_name
                doc.metadata["filename"] = file_name
            pdf_map[file_name] = pages
        except Exception as exc:
            st.warning(f"Could not load {file_name} for summarization: {exc}")
    return pdf_map


# ── Summarization strategy constants ─────────────────────────────────────────
# Groq TPM limit for this model is 8 000 tokens (~3 chars ≈ 1 token).
#
# SINGLE-PASS  (small docs ≤ SUMMARY_SINGLEPASS_PAGE_LIMIT pages)
#   All pages are concatenated and sent in ONE call.
#   Max content: SUMMARY_SINGLEPASS_CHARS chars ≈ 1 900 tokens.
#   With ~400-token prompt overhead → ~2 300 tokens total, well under 8k TPM.
#   Typical 10–30 page project report = 1 API call, low latency.
#
# MAP-REDUCE   (large docs > SUMMARY_SINGLEPASS_PAGE_LIMIT pages)
#   Pages split into SUMMARY_BATCH_CHARS batches; each batch → 1 MAP call,
#   then partial summaries merged in a single REDUCE call.
#   Scales to arbitrarily large documents.

SUMMARY_SINGLEPASS_PAGE_LIMIT = 50       # pages; docs at-or-below use single-pass
SUMMARY_SINGLEPASS_CHARS      = 120_000  # max total content chars for single-pass (~30k tokens)
SUMMARY_BATCH_CHARS           = 8_000    # max chars per map-step batch
SUMMARY_REDUCE_CHARS          = 100_000  # max chars of partial summaries for reduce


def _chunk_pages_for_map(
    pdf_map: dict[str, List[Document]]
) -> tuple[List[tuple[str, str]], List[str]]:
    """Split all PDF pages into text batches safe for LLM context window.

    Returns:
        batches   — list of (filename_label, batch_text) tuples
        sources   — human-readable source labels for attribution
    """
    batches: List[tuple[str, str]] = []
    sources: List[str] = []

    for filename, pages in pdf_map.items():
        sources.append(f"PDF: {filename} ({len(pages)} pages)")
        current_batch: List[str] = []
        current_len = 0

        for page in pages:
            page_num = page.metadata.get("page", "?")
            text     = page.page_content.strip()
            if not text:
                continue
            page_str = f"[Page {int(page_num)+1 if isinstance(page_num, int) else page_num}]\n{text}"

            if current_len + len(page_str) > SUMMARY_BATCH_CHARS and current_batch:
                batches.append((filename, "\n\n".join(current_batch)))
                current_batch = []
                current_len   = 0

            current_batch.append(page_str)
            current_len += len(page_str)

        if current_batch:
            batches.append((filename, "\n\n".join(current_batch)))

    return batches, sources


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH STATE
# ─────────────────────────────────────────────────────────────────────────────

class GraphState(TypedDict, total=False):
    question:         str
    history:          List[dict]
    documents:        List[Document]
    sources:          List[str]
    source_details:   List[dict]
    needs_web_search: bool
    source_type:      str
    answer:           str
    trusted_domains:  List[str]
    source_mode:      str   # "hybrid" | "docs_only" | "web_only"
    is_summary:       bool  # NEW: True when summarization intent detected
    preferred_model:  str


# ─────────────────────────────────────────────────────────────────────────────
# ROUTING
# ─────────────────────────────────────────────────────────────────────────────

def route_from_start(state: GraphState) -> str:
    """Primary router: send summary-intent queries to summarize_node, others to retrieve."""
    if state.get("is_summary"):
        return "summarize"
    return "retrieve"


def route_after_retrieval(state: GraphState) -> str:
    mode = state.get("source_mode", "hybrid")
    if mode == "docs_only":
        return "generate"
    return "web_search" if state.get("needs_web_search") else "generate"


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARIZATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _total_page_count(pdf_map: dict[str, List[Document]]) -> int:
    return sum(len(pages) for pages in pdf_map.values())


def _build_singlepass_context(pdf_map: dict[str, List[Document]]) -> str:
    """Concatenate all page text up to SUMMARY_SINGLEPASS_CHARS."""
    all_pages: List[tuple[str, Document]] = []
    for filename, pages in pdf_map.items():
        for doc in pages:
            all_pages.append((filename, doc))

    full_text_parts: List[str] = []
    total = 0
    for filename, doc in all_pages:
        page_num = doc.metadata.get("page", "?")
        text     = doc.page_content.strip()
        if not text:
            continue
        part = f"[{filename} · Page {int(page_num)+1 if isinstance(page_num, int) else page_num}]\n{text}"
        if total + len(part) > SUMMARY_SINGLEPASS_CHARS:
            break
        full_text_parts.append(part)
        total += len(part)

    return "\n\n".join(full_text_parts)


_SUMMARY_GUIDELINES = (
    "1. **Overview & Document Purpose**: Explain the main goal, scope, author/organization, and target audience.\n"
    "2. **Exhaustive Unit & Section Breakdown**: Dynamically adapt markdown headings to match the actual units, modules, or sections of the document. Provide a detailed summary for EVERY single unit/section present in the document. Do NOT omit or skip any units or sections.\n"
    "3. **In-Depth Technical Details**: For every section/unit, explicitly detail the specific problem statements, challenges, required components, success criteria, and tools/frameworks mentioned.\n"
    "4. **Key Takeaways & Deliverables**: Conclude with overarching requirements, compliance standards, and production-readiness criteria."
)


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARIZE NODE
# ─────────────────────────────────────────────────────────────────────────────

def summarize_node(state: GraphState) -> GraphState:
    """Adaptive summarization with full document coverage and dynamic section breakdown."""
    history  = state.get("history", [])
    pdf_map  = load_all_pdf_pages()

    if not pdf_map:
        return {
            "answer": (
                "⚠️ **No documents found.**\n\n"
                "Please upload one or more PDFs using the sidebar, "
                "then click **Ingest / Re-ingest PDFs** before requesting a summary."
            ),
            "sources":     [],
            "source_type": "summary_no_docs",
            "documents":   [],
        }

    total_pages  = _total_page_count(pdf_map)
    doc_list     = ", ".join(pdf_map.keys())
    source_labels = [f"PDF: {fn} ({len(pg)} pages)" for fn, pg in pdf_map.items()]
    all_docs     = [doc for pages in pdf_map.values() for doc in pages]
    history_text = _format_history(history)
    preferred_model = state.get("preferred_model") or LLM_MODEL_ID

    use_single_pass = total_pages <= SUMMARY_SINGLEPASS_PAGE_LIMIT
    strategy_label  = "single-pass" if use_single_pass else "map-reduce"
    print(
        f"[summarize_node] {total_pages} total page(s) across {len(pdf_map)} file(s) "
        f"-> using {strategy_label} strategy (threshold={SUMMARY_SINGLEPASS_PAGE_LIMIT})"
    )

    # ══════════════════════════════════════════════════════════════════════════
    # SINGLE-PASS PATH  (small / medium documents)
    # ══════════════════════════════════════════════════════════════════════════
    if use_single_pass:
        context = _build_singlepass_context(pdf_map)

        prompt = (
            f"You are an expert document analyst. Document(s): {doc_list}\n\n"
            "Produce an **exhaustive, highly detailed summary** that covers the ENTIRE document from start to finish.\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "- Do NOT use a rigid or generic template. Adapt your section headings to match the actual units, modules, or topics in the document (e.g. Unit 1: AI Asset Inventory, Unit 2: Identity & Access, Unit 3: Runtime Guardrails, etc.).\n"
            "- Cover EVERY section, problem statement, challenge, and success criterion in detail across all pages.\n"
            "- Be thorough and specific — name actual technologies, metrics, frameworks, and methods.\n\n"
            f"{_SUMMARY_GUIDELINES}\n\n"
            f"Recent conversation:\n{history_text}\n\n"
            f"--- DOCUMENT CONTENT ---\n{context}\n--- END ---\n\n"
            "Detailed document summary:"
        )

        try:
            print("[summarize_node] Single-pass: invoking LLM")
            resp = invoke_with_fallback(prompt, preferred_model=preferred_model)
            return {
                "answer":      resp.content,
                "sources":     source_labels,
                "source_type": "summary",
                "documents":   all_docs,
            }
        except Exception as exc:
            print(f"[summarize_node] Single-pass failed: {exc}")
            return {
                "answer": _friendly_model_error_message(exc),
                "sources":     source_labels,
                "source_type": "summary",
                "documents":   [],
            }

    # ══════════════════════════════════════════════════════════════════════════
    # MAP-REDUCE PATH  (very large documents > 50 pages)
    # ══════════════════════════════════════════════════════════════════════════
    batches, _ = _chunk_pages_for_map(pdf_map)
    partial_summaries: List[str] = []

    print(f"[summarize_node] Map-reduce: {len(batches)} batch(es) to process")

    # ── MAP phase ─────────────────────────────────────────────────────────────
    for idx, (filename, batch_text) in enumerate(batches):
        map_prompt = (
            f"You are summarizing a section of the document '{filename}' "
            f"(batch {idx + 1} of {len(batches)}).\n\n"
            "Extract ALL key information, problem statements, units, techniques, technologies, and requirements explicitly present in this section.\n\n"
            f"--- DOCUMENT SECTION ---\n{batch_text}\n--- END SECTION ---\n\n"
            "Detailed section extraction:"
        )
        try:
            resp    = invoke_with_fallback(map_prompt, preferred_model=preferred_model)
            partial = resp.content.strip()
            partial_summaries.append(f"[From: {filename}, batch {idx + 1}]\n{partial}")
            print(f"[summarize_node] MAP {idx + 1}/{len(batches)} done ({len(partial)} chars)")
        except Exception as exc:
            print(f"[summarize_node] MAP batch {idx + 1} failed: {exc}")
            partial_summaries.append(
                f"[From: {filename}, batch {idx + 1}] (extraction failed: {exc})"
            )

    if not partial_summaries or all("extraction failed" in p for p in partial_summaries):
        return {
            "answer": "The language model is currently unavailable. Please try again later.",
            "sources":     source_labels,
            "source_type": "summary",
            "documents":   [],
        }

    # ── REDUCE phase ──────────────────────────────────────────────────────────
    combined = "\n\n".join(partial_summaries)
    if len(combined) > SUMMARY_REDUCE_CHARS:
        combined = combined[:SUMMARY_REDUCE_CHARS]

    reduce_prompt = (
        f"You are an expert document analyst. Below are key-point extracts "
        f"from ALL sections of the document(s): {doc_list}\n\n"
        "Synthesise these into an **exhaustive, in-depth document summary** following these guidelines:\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "- Do NOT follow a generic or rigid template. Adapt markdown headings to match the actual units, modules, or sections of the document.\n"
        "- Cover EVERY section and unit from beginning to end without skipping any topics.\n"
        "- Include specific problem statements, challenges, requirements, technologies, and success criteria for each unit.\n\n"
        f"{_SUMMARY_GUIDELINES}\n\n"
        f"Recent conversation:\n{history_text}\n\n"
        f"--- EXTRACTED KEY POINTS ---\n{combined}\n--- END ---\n\n"
        "Comprehensive document summary:"
    )

    try:
        print("[summarize_node] REDUCE phase: generating final summary")
        resp = invoke_with_fallback(reduce_prompt, preferred_model=preferred_model)
        return {
            "answer":      resp.content,
            "sources":     source_labels,
            "source_type": "summary",
            "documents":   all_docs,
        }
    except Exception as exc:
        print(f"[summarize_node] REDUCE phase failed: {exc}")
        fallback = (
            "⚠️ **Final synthesis failed** — here are the per-section extracts:\n\n"
            + "\n\n".join(partial_summaries)
        )
        return {
            "answer":      fallback,
            "sources":     source_labels,
            "source_type": "summary",
            "documents":   [],
        }


# ─────────────────────────────────────────────────────────────────────────────
# EXISTING NODES (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_node(state: GraphState) -> GraphState:
    mode = state.get("source_mode", "hybrid")

    if mode == "web_only":
        print("[retrieve_node] source_mode=web_only -> skipping RAG, forcing web fallback")
        return {"documents": [], "sources": [], "needs_web_search": True}

    question    = state["question"]
    vectorstore = get_vectorstore()
    retriever   = create_retriever()

    if vectorstore is None:
        print("[retrieve_node] vectorstore is None -> web fallback")
        return {"documents": [], "sources": [], "needs_web_search": True}

    relevant_docs: List[Document] = []
    source_details: List[dict] = []

    try:
        docs_and_scores = vectorstore.similarity_search_with_relevance_scores(
            question, k=RETRIEVAL_K
        )

        print(f"[retrieve_node] Raw (doc, score) pairs returned ({len(docs_and_scores)} total):")
        for i, (doc, score) in enumerate(docs_and_scores):
            snippet = doc.page_content[:80].replace("\n", " ")
            print(f"  [{i}] score={score:.4f} | {snippet}...")

        if not docs_and_scores:
            print("[retrieve_node] similarity_search returned 0 results -> web fallback")
            return {"documents": [], "sources": [], "source_details": [], "needs_web_search": True}

        all_scores = [score for _, score in docs_and_scores]
        max_score  = max(all_scores)

        if max_score > 1.0:
            DISTANCE_CEILING = 1.5
            matched = [(doc, score) for doc, score in docs_and_scores if score <= DISTANCE_CEILING]
            relevant_docs = [doc for doc, _ in matched]
            print(
                f"[retrieve_node] Scores appear to be raw distances (max={max_score:.4f}). "
                f"Keeping docs with distance <= {DISTANCE_CEILING}. "
                f"Surviving: {len(relevant_docs)}/{len(docs_and_scores)}"
            )
        else:
            matched = [(doc, score) for doc, score in docs_and_scores if score >= RETRIEVAL_THRESHOLD]
            relevant_docs = [doc for doc, _ in matched]
            print(
                f"[retrieve_node] Scores are similarities (max={max_score:.4f}). "
                f"Keeping docs with score >= {RETRIEVAL_THRESHOLD}. "
                f"Surviving: {len(relevant_docs)}/{len(docs_and_scores)}"
            )

        for doc, score in matched:
            source_details.append({
                "label": _normalize_source_label(doc),
                "snippet": doc.page_content.strip()[:450],
                "kind": "rag",
                "score": float(score),
            })

    except Exception as exc:
        print(f"[retrieve_node] similarity_search_with_relevance_scores raised: {exc}")
        print("[retrieve_node] Falling back to retriever.invoke() (no score filter)")
        try:
            relevant_docs = retriever.invoke(question) if retriever is not None else []
            for doc in relevant_docs:
                source_details.append({
                    "label": _normalize_source_label(doc),
                    "snippet": doc.page_content.strip()[:450],
                    "kind": "rag",
                    "score": None,
                })
            print(f"[retrieve_node] retriever.invoke() returned {len(relevant_docs)} docs")
        except Exception as fallback_exc:
            print(f"[retrieve_node] retriever.invoke() also raised: {fallback_exc}")
            relevant_docs = []

    if not relevant_docs:
        print("[retrieve_node] No relevant docs after filtering -> web fallback triggered")
        return {"documents": [], "sources": [], "source_details": [], "needs_web_search": True}

    print(f"[retrieve_node] {len(relevant_docs)} relevant docs found -> using RAG, no web fallback")
    return {
        "documents":        relevant_docs,
        "sources":          _build_source_summary(relevant_docs),
        "source_details":   source_details,
        "needs_web_search": False,
        "source_type":      "rag",
    }


def web_search_node(state: GraphState) -> GraphState:
    question        = state["question"]
    trusted_domains = state.get("trusted_domains", [])

    if not trusted_domains:
        print("[web_search_node] trusted_domains is empty -> blocking web search (P1)")
        return {
            "documents":   [],
            "sources":     [],
            "source_type": "web_no_trusted_config",
        }

    tavily_search  = TavilySearch(max_results=WEB_MAX_RESULTS, search_depth="advanced")
    search_results = tavily_search.invoke(question)
    scraped_docs   = []
    source_labels  = []

    if not search_results or "results" not in search_results:
        return {"documents": [], "sources": [], "source_type": "web"}

    raw_results      = search_results["results"][:WEB_MAX_RESULTS]
    filtered_results = [r for r in raw_results if is_trusted(r.get("url", ""), trusted_domains)]

    if not filtered_results:
        print("[web_search_node] All results filtered out by trusted-source policy")
        return {
            "documents":   [],
            "sources":     [],
            "source_type": "web_no_trusted",
        }

    print(
        f"[web_search_node] Trusted-source filter: "
        f"{len(filtered_results)}/{len(raw_results)} results kept"
    )

    for result in filtered_results:
        url     = result.get("url")
        title   = result.get("title")
        snippet = result.get("content") or result.get("snippet") or ""

        if url:
            if title:
                source_labels.append(f"Web: {title} ({url})")
            else:
                source_labels.append(f"Web: {url}")

            try:
                loader = WebBaseLoader(url)
                docs   = loader.load()
                for doc in docs:
                    doc.metadata["source"] = url
                    if title:
                        doc.metadata["title"] = title
                    doc.page_content = doc.page_content[:2000]
                scraped_docs.extend(docs)
                continue
            except Exception as e:
                st.warning(f"Error scraping {url}: {e}")

        if snippet:
            scraped_docs.append(Document(
                page_content=snippet,
                metadata={"source": url or title or "web search result", "title": title or ""}
            ))

    sources = source_labels if source_labels else _build_source_summary(scraped_docs)
    source_details = [
        {
            "label": _normalize_source_label(doc),
            "snippet": doc.page_content.strip()[:450],
            "kind": "web",
            "score": None,
        }
        for doc in scraped_docs
    ]
    return {"documents": scraped_docs, "sources": sources, "source_details": source_details, "source_type": "web"}


def generate_node(state: GraphState) -> GraphState:
    question    = state["question"]
    documents   = state["documents"]
    history     = state.get("history", [])
    source_type = state.get("source_type", "rag")

    if source_type == "web_no_trusted_config":
        return {
            "answer": (
                "⚠️ **Web search blocked:** no trusted sources are configured.\n\n"
                "Please add one or more trusted domains in the sidebar "
                "(🌐 **Trusted Sources**) before using web search. "
                "If you have uploaded PDFs, try rephrasing your question so "
                "it can be answered from the knowledge base."
            ),
            "sources":     [],
            "source_type": "web_no_trusted_config",
        }

    if source_type == "web_no_trusted":
        return {
            "answer": (
                "⚠️ **No answer generated:** all web search results came from untrusted domains.\n\n"
                "Please add relevant trusted sources in the sidebar "
                "(🌐 **Trusted Sources**) or refine your query."
            ),
            "sources":     [],
            "source_type": "web_no_trusted",
        }

    context = "\n\n".join(
        f"[{_normalize_source_label(doc)}]\n{doc.page_content}"
        for doc in documents[:10]
    )
    history_text = _format_history(history)
    prompt = f"""You are a grounded Q&A assistant.
Use the recent conversation history and the provided context to answer the user's question.
If the answer is not supported by the context, say you cannot find enough information.

Recent conversation:
{history_text}

Context:
{context if context else 'No retrieved context.'}

Question:
{question}

Answer:"""
    preferred_model = state.get("preferred_model") or LLM_MODEL_ID
    try:
        response = invoke_with_fallback(prompt, preferred_model=preferred_model)
        return {
            "answer":         response.content,
            "sources":        state.get("sources", _build_source_summary(documents)),
            "source_details": state.get("source_details", []),
            "source_type":    source_type,
        }
    except Exception as exc:
        return {
            "answer":         _friendly_model_error_message(exc),
            "sources":        state.get("sources", _build_source_summary(documents)),
            "source_details": state.get("source_details", []),
            "source_type":    source_type,
        }


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH — uses the local, token-budgeted summarize_node defined ABOVE.
#
# NOTE (fix applied): previously this function did:
#     from summary_node import summarize_node as _summarize_node
#     workflow.add_node("summarize", _summarize_node)
# That silently swapped in a DIFFERENT implementation from an external
# `summary_node.py` module which apparently had no char/page budgeting,
# causing prompts as large as ~25,794 tokens to be sent against an 8,000
# TPM model limit (413 "Request too large" errors).
#
# The fix: register THIS file's `summarize_node` (single-pass ≤5,500 chars,
# map-reduce batching at ≤3,500 chars/batch) directly, and drop the external
# import entirely so there's only one summarization code path.
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def build_graph():
    workflow = StateGraph(GraphState)

    # Nodes — all defined locally in this file, single source of truth.
    workflow.add_node("retrieve",   retrieve_node)
    workflow.add_node("summarize",  summarize_node)   # ← local, token-budgeted version
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate",   generate_node)

    # START → conditional branch: summarize vs retrieve
    workflow.add_conditional_edges(
        START, route_from_start,
        {"summarize": "summarize", "retrieve": "retrieve"}
    )

    # summarize_node exits directly to END (generates its own answer)
    workflow.add_edge("summarize", END)

    # Normal RAG path
    workflow.add_conditional_edges(
        "retrieve", route_after_retrieval,
        {"generate": "generate", "web_search": "web_search"}
    )
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()



# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


def _get_kb_pdfs() -> List[str]:
    os.makedirs(KNOWLEDGE_BASE_DIR, exist_ok=True)
    return sorted(f for f in os.listdir(KNOWLEDGE_BASE_DIR) if f.lower().endswith(".pdf"))


def _get_chroma_chunk_count() -> int:
    vs = get_vectorstore()
    if vs is None:
        return 0
    try:
        return int(vs._collection.count())
    except Exception:
        return 0


def _build_chat_export_markdown(messages: List[dict]) -> str:
    lines = ["# NeuralRAG Research Session\n"]
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            lines.append(f"## Query\n\n{content}\n")
        else:
            src_type = msg.get("source_type", "rag")
            lines.append(f"### Response (`{src_type}`)\n\n{content}\n")
            if msg.get("domain_list"):
                lines.append("**Sources:** " + ", ".join(msg["domain_list"]) + "\n")
        lines.append("---\n")
    return "\n".join(lines)


def _trigger_index_pdfs():
    with st.spinner("Embedding knowledge base into ChromaDB…"):
        doc_count = ingest_pdfs_into_vectordb()
        st.cache_resource.clear()
        if doc_count > 0:
            st.toast(f"Indexed {doc_count} pages into vector store")
            st.success(f"Indexed {doc_count} pages successfully.")
        else:
            st.warning("No PDF pages found to index.")


def render_sidebar():
    with st.sidebar:
        # ── Brand ─────────────────────────────────────────────────────────────
        st.markdown(
            f"""
            <div class="nr-sb-brand">
              {brand_mark_svg(36, uid="sbBrand")}
              <div>
                <div class="nr-sb-title">NeuralRAG</div>
                <div class="nr-sb-sub">Intelligence Studio</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Model Selection ───────────────────────────────────────────────────
        with st.container(border=True, key="sb_card_model"):
            st.markdown(
                f'<div class="nr-card-head"><span class="nr-card-label">{svg_icon("cpu", 14)} Active Model</span></div>',
                unsafe_allow_html=True,
            )
            if "selected_model" not in st.session_state:
                st.session_state.selected_model = DEFAULT_MODEL

            selected_model = st.selectbox(
                "model_selector",
                options=SUPPORTED_MODELS,
                index=SUPPORTED_MODELS.index(st.session_state.selected_model) if st.session_state.selected_model in SUPPORTED_MODELS else 0,
                label_visibility="collapsed",
                key="selected_model_dropdown",
            )
            st.session_state.selected_model = selected_model
            st.markdown(
                '<div style="font-size:0.71rem; color:var(--text-muted); margin-top:4px;">'
                'Automatic fallback enabled on rate limits</div>',
                unsafe_allow_html=True,
            )

        # ── Knowledge Mode ────────────────────────────────────────────────────
        with st.container(border=True, key="sb_card_mode"):
            st.markdown(
                f'<div class="nr-card-head"><span class="nr-card-label">{svg_icon("zap", 14)} Routing Mode</span></div>',
                unsafe_allow_html=True,
            )
            mode_labels = {
                "hybrid":    "Hybrid · RAG + Web",
                "docs_only": "Documents Only",
                "web_only":  "Trusted Web Only",
            }
            mode_keys   = list(mode_labels.keys())
            mode_values = list(mode_labels.values())

            if "source_mode" not in st.session_state:
                st.session_state.source_mode = "hybrid"

            current_idx = mode_keys.index(st.session_state.source_mode)
            selected = st.radio(
                "source_mode_radio",
                options=mode_values,
                index=current_idx,
                label_visibility="collapsed",
            )
            st.session_state.source_mode = mode_keys[mode_values.index(selected)]

            mode_desc = {
                "hybrid":    "Queries ChromaDB first; escalates to trusted web if confidence is low.",
                "docs_only": "Strictly grounded in uploaded PDFs. Zero external network calls.",
                "web_only":  "Bypasses local vectors and queries whitelisted web domains only.",
            }
            st.markdown(
                f'<div style="font-size:0.72rem; color:var(--text-muted); margin-top:6px; line-height:1.45;">'
                f'{mode_desc[st.session_state.source_mode]}</div>',
                unsafe_allow_html=True,
            )

        # ── Documents ─────────────────────────────────────────────────────────
        with st.container(border=True, key="sb_card_docs"):
            pdf_files = _get_kb_pdfs()
            pdf_count = len(pdf_files)
            pill_cls = "ok" if pdf_count else "warn"
            pill_lbl = f"{pdf_count} PDF{'s' if pdf_count != 1 else ''}" if pdf_count else "Empty"
            st.markdown(
                f'<div class="nr-card-head">'
                f'<span class="nr-card-label">{svg_icon("file", 14)} Knowledge Base</span>'
                f'<span class="nr-pill {pill_cls}"><span class="nr-dot"></span>{pill_lbl}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if "saved_pdf_names" not in st.session_state:
                st.session_state.saved_pdf_names = set()

            uploaded_files = st.file_uploader(
                "Upload PDFs",
                type=["pdf"],
                accept_multiple_files=True,
                key="pdf_uploader",
                label_visibility="collapsed",
            )
            if uploaded_files:
                new_files = [uf for uf in uploaded_files if uf.name not in st.session_state.saved_pdf_names]
                if new_files:
                    saved = save_uploaded_pdfs(new_files)
                    if saved:
                        st.session_state.saved_pdf_names.update(saved)
                        st.success(f"Saved {len(saved)} file(s) — click Index below.")

            for idx, pdf in enumerate(pdf_files):
                col_pdf, col_del = st.columns([5, 1], vertical_alignment="center")
                safe_pdf = html.escape(pdf)
                col_pdf.markdown(
                    f'<div class="nr-list-item">'
                    f'<span class="nr-list-icon">{svg_icon("file", 13)}</span>'
                    f'<span class="nr-list-name" title="{safe_pdf}">{safe_pdf}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if col_del.button("✕", key=f"del_pdf_{idx}_{pdf}", help=f"Remove {pdf}"):
                    try:
                        os.remove(os.path.join(KNOWLEDGE_BASE_DIR, pdf))
                        st.session_state.saved_pdf_names.discard(pdf)
                        st.rerun()
                    except OSError as e:
                        st.error(f"Could not remove {pdf}: {e}")

            if st.button("Index / Re-index Vectors", key="sb_index_btn", use_container_width=True, type="primary" if pdf_count and _get_chroma_chunk_count() == 0 else "secondary"):
                _trigger_index_pdfs()

        # ── Trusted Sources ───────────────────────────────────────────────────
        with st.container(border=True, key="sb_card_trust"):
            trusted_domains = load_trusted_sources()
            t_cls = "ok" if trusted_domains else "err"
            t_lbl = f"{len(trusted_domains)} active" if trusted_domains else "Blocked"
            st.markdown(
                f'<div class="nr-card-head">'
                f'<span class="nr-card-label">{svg_icon("shield_check", 14)} Trusted Domains</span>'
                f'<span class="nr-pill {t_cls}"><span class="nr-dot"></span>{t_lbl}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            for i, domain in enumerate(trusted_domains):
                col_d, col_r = st.columns([5, 1], vertical_alignment="center")
                safe_dom = html.escape(domain)
                col_d.markdown(
                    f'<div class="nr-list-item">'
                    f'<span class="nr-list-icon ok">{svg_icon("check", 13)}</span>'
                    f'<span class="nr-list-name">{safe_dom}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if col_r.button("✕", key=f"rm_domain_{i}", help=f"Remove {domain}"):
                    new_list = [d for j, d in enumerate(trusted_domains) if j != i]
                    save_trusted_sources(new_list)
                    st.rerun()

            with st.form(key="add_domain_form", clear_on_submit=True):
                new_domain = st.text_input("Add domain", placeholder="arxiv.org", label_visibility="collapsed")
                submitted = st.form_submit_button("Add Trusted Domain", use_container_width=True)
                if submitted and new_domain.strip():
                    valid, result = validate_domain(new_domain)
                    if not valid:
                        st.error(result)
                    elif result in trusted_domains:
                        st.info(f"{result} is already trusted")
                    else:
                        trusted_domains.append(result)
                        save_trusted_sources(trusted_domains)
                        st.toast(f"Added trusted domain: {result}")
                        st.rerun()

        # ── System Diagnostics ────────────────────────────────────────────────
        with st.container(border=True, key="sb_card_sys"):
            chunk_count = _get_chroma_chunk_count()
            chroma_ok = chunk_count > 0
            st.markdown(
                f"""
                <div class="nr-card-head">
                  <span class="nr-card-label">{svg_icon("activity", 14)} System Telemetry</span>
                </div>
                <div class="nr-stat-grid">
                  <div class="nr-stat-row">
                    <span class="nr-stat-label">Vector Store</span>
                    <span class="nr-stat-value {'ok' if chroma_ok else 'err'}">{'Online · ' + str(chunk_count) + ' chunks' if chroma_ok else 'Offline / Empty'}</span>
                  </div>
                  <div class="nr-stat-row">
                    <span class="nr-stat-label">LLM</span>
                    <span class="nr-stat-value" title="{html.escape(st.session_state.selected_model)}">{html.escape(st.session_state.selected_model)}</span>
                  </div>
                  <div class="nr-stat-row">
                    <span class="nr-stat-label">Embeddings</span>
                    <span class="nr-stat-value">MiniLM-L6-v2</span>
                  </div>
                  <div class="nr-stat-row">
                    <span class="nr-stat-label">Web Search</span>
                    <span class="nr-stat-value">Tavily Policy</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if st.session_state.get("messages"):
            col_exp, col_clr = st.columns(2)
            with col_exp:
                st.download_button(
                    "Export .md",
                    data=_build_chat_export_markdown(st.session_state.messages),
                    file_name="neuralrag_session.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with col_clr:
                if st.button("Clear Chat", use_container_width=True):
                    st.session_state.messages = []
                    st.rerun()


def render_header():
    active_model = st.session_state.get("selected_model", DEFAULT_MODEL)
    source_mode  = st.session_state.get("source_mode", "hybrid").upper()
    chunk_count  = _get_chroma_chunk_count()
    pdf_count    = len(_get_kb_pdfs())
    trust_count  = len(load_trusted_sources())

    st.markdown(
        f"""
        <div class="nr-header">
          <div class="nr-header-left">
            {brand_mark_svg(38, uid="hdrBrand")}
            <div>
              <div class="nr-header-title">
                NeuralRAG
                <span class="nr-header-ver">LANGGRAPH STUDIO</span>
              </div>
              <div class="nr-header-sub">Grounded PDF retrieval, adaptive summarization &amp; trust-gated web intelligence</div>
            </div>
          </div>
          <div class="nr-telemetry-strip">
            <span class="nr-chip">{svg_icon("cpu", 13)} <strong>{html.escape(active_model)}</strong></span>
            <span class="nr-chip">{svg_icon("layers", 13)} Mode: <strong>{html.escape(source_mode)}</strong></span>
            <span class="nr-chip">{svg_icon("database", 13)} <strong>{chunk_count}</strong> chunks · <strong>{pdf_count}</strong> PDF{'s' if pdf_count != 1 else ''}</span>
            <span class="nr-chip live"><span class="nr-dot"></span>{trust_count} TRUSTED</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state():
    """Architectural hero & interactive quick-start cards."""
    pdf_files = _get_kb_pdfs()
    chunk_count = _get_chroma_chunk_count()
    trust_count = len(load_trusted_sources())

    st.markdown(
        f"""
        <div class="nr-hero">
          <div class="nr-hero-eyebrow">{svg_icon("sparkles", 13)} Grounded Multi-Source Research Engine</div>
          <h1 class="nr-hero-title">Interrogate documents with <em>verifiable</em> precision.</h1>
          <p class="nr-hero-sub">
            Ask complex questions across your local PDF corpus, generate adaptive section-by-section summaries, or escalate seamlessly to policy-whitelisted web domains.
          </p>
          <div class="nr-hero-stats">
            <span>Documents: <b>{len(pdf_files)} PDF{'s' if len(pdf_files) != 1 else ''}</b></span>
            <span>·</span>
            <span>Vector Index: <b>{chunk_count} chunks</b></span>
            <span>·</span>
            <span>Whitelisted Domains: <b>{trust_count}</b></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pdf_files and chunk_count == 0:
        with st.container(border=True, key="prompt_card_index_banner"):
            c1, c2 = st.columns([4, 1], vertical_alignment="center")
            c1.markdown(
                f'<div style="display:flex; align-items:center; gap:10px;">'
                f'<span style="color:var(--amber);">{svg_icon("database", 18)}</span>'
                f'<div><strong style="color:var(--text-primary);">PDFs detected on disk ({len(pdf_files)})</strong>'
                f'<div style="font-size:0.8rem; color:var(--text-secondary);">Index your documents into ChromaDB to unlock semantic chunk retrieval.</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if c2.button("Index Now", key="hero_index_now", type="primary", use_container_width=True):
                _trigger_index_pdfs()
                st.rerun()

    cards = [
        {
            "key": "prompt_card_summary",
            "icon": "book_open",
            "tone": "violet",
            "tag": "Full Corpus",
            "title": "Executive Document Summary",
            "desc": "Adaptively synthesize every unit, section, and deliverable across uploaded PDFs.",
            "btn": "Summarize Document",
            "prompt": "Summarize the document",
        },
        {
            "key": "prompt_card_tech",
            "icon": "wrench",
            "tone": "",
            "tag": "Architecture",
            "title": "Extract Stack & Tooling",
            "desc": "Identify frameworks, libraries, protocols, and technical specifications.",
            "btn": "Extract Tech Stack",
            "prompt": "What technologies or tools are used in this project?",
        },
        {
            "key": "prompt_card_method",
            "icon": "microscope",
            "tone": "teal",
            "tag": "Deep Analysis",
            "title": "Analyze Methodology",
            "desc": "Drill into evaluation criteria, workflows, parameters, and key findings.",
            "btn": "Analyze Methodology",
            "prompt": "What is the methodology and key findings described in the document?",
        },
        {
            "key": "prompt_card_web",
            "icon": "globe",
            "tone": "emerald",
            "tag": "Trusted Web",
            "title": "Cross-Reference Live Web",
            "desc": "Query whitelisted domains for fresh corroborating research and context.",
            "btn": "Cross-Reference Web",
            "prompt": "Search trusted sources for the latest research related to this document",
        },
    ]

    cols = st.columns(4, gap="small")
    for idx, card in enumerate(cards):
        with cols[idx]:
            with st.container(border=True, key=card["key"]):
                st.markdown(
                    f"""
                    <div class="nr-pcard-top">
                      <div class="nr-pcard-icon {card['tone']}">{svg_icon(card['icon'], 16)}</div>
                      <span class="nr-pcard-tag">{card['tag']}</span>
                    </div>
                    <div class="nr-pcard-title">{card['title']}</div>
                    <div class="nr-pcard-desc">{card['desc']}</div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(card["btn"], key=f"launch_{card['key']}", use_container_width=True):
                    st.session_state.pending_prompt = card["prompt"]
                    st.rerun()


def _badge_html(source_type: Optional[str]) -> str:
    """Return crisp vector-icon badge for source attribution."""
    if source_type == "rag":
        return f'<span class="nr-pill rag">{svg_icon("file", 12)} PDF Knowledge</span>'
    elif source_type == "web":
        return f'<span class="nr-pill ok">{svg_icon("globe", 12)} Trusted Web</span>'
    elif source_type == "summary":
        return f'<span class="nr-pill summary">{svg_icon("book_open", 12)} Document Summary</span>'
    elif source_type in ("web_no_trusted", "web_no_trusted_config"):
        return f'<span class="nr-pill err">{svg_icon("shield_alert", 12)} Policy Blocked</span>'
    return f'<span class="nr-pill neutral">{svg_icon("sparkles", 12)} Assistant</span>'


def render_message(
    role: str,
    content: str,
    source: str = None,
    source_type: str = None,
    domain_list: List[str] = None,
    source_details: List[dict] = None,
    trace_steps: List[dict] = None,
    elapsed_ms: Optional[int] = None,
    msg_id: int = 0,
    is_latest: bool = False,
):
    if role == "user":
        safe_content = html.escape(content).replace("\n", "<br>")
        st.markdown(
            f'<div class="nr-user-row"><div class="nr-user-bubble">{safe_content}</div></div>',
            unsafe_allow_html=True,
        )
        return

    with st.container(border=True, key=f"ai_card_{msg_id}"):
        badge = _badge_html(source_type)
        title_label = "Executive Summary" if source_type == "summary" else "NeuralRAG Synthesis"
        latency_html = (
            f'<span class="nr-latency">{svg_icon("clock", 12)} {elapsed_ms / 1000:.2f}s</span>'
            if isinstance(elapsed_ms, (int, float))
            else ""
        )

        st.markdown(
            f"""
            <div class="nr-ai-head">
              <div class="nr-ai-id">
                <div class="nr-ai-avatar">{brand_mark_svg(18, uid=f"msgBrand{msg_id}")}</div>
                <span class="nr-ai-name">{title_label}</span>
              </div>
              <div class="nr-ai-meta">
                {latency_html}
                {badge}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(content)

        if domain_list:
            pill_cls = "rag" if source_type in ("rag", "summary") else "web"
            icon_name = "file" if pill_cls == "rag" else "globe"
            pills = "".join(
                f'<span class="nr-src-pill {pill_cls}">{svg_icon(icon_name, 11)} {html.escape(d)}</span>'
                for d in domain_list
            )
            st.markdown(
                f'<div class="nr-sources-bar"><span class="nr-sources-lbl">Grounded In</span>{pills}</div>',
                unsafe_allow_html=True,
            )

        # Working interactive toolbar (TTS + Copy via sandboxed iframe + native feedback & regenerate)
        col_js, col_fb, col_regen = st.columns([5, 2, 2], vertical_alignment="center")
        with col_js:
            components.html(build_action_bar_html(content), height=36)
        with col_fb:
            st.feedback("thumbs", key=f"fb_{msg_id}")
        with col_regen:
            if st.button("Regenerate", key=f"regen_{msg_id}", use_container_width=True):
                # Find the preceding user prompt
                prev_prompt = None
                for j in range(msg_id - 1, -1, -1):
                    if st.session_state.messages[j].get("role") == "user":
                        prev_prompt = st.session_state.messages[j].get("content")
                        break
                if prev_prompt:
                    st.session_state.messages = st.session_state.messages[:msg_id]
                    st.session_state.pending_prompt = prev_prompt
                    st.rerun()

        if source_details or source:
            count_lbl = f" ({len(source_details)})" if source_details else ""
            with st.expander(f"Evidence & Citations{count_lbl}", expanded=False):
                if source_details:
                    st.html(render_evidence_cards_html(source_details))
                elif source:
                    st.code(source, language=None)

        if trace_steps:
            with st.expander("Pipeline Execution Trace", expanded=False):
                st.markdown(_build_trace_html(trace_steps, title="Recorded LangGraph Run"), unsafe_allow_html=True)

    # Smart follow-up chips on the latest assistant message
    if is_latest and source_type not in ("web_no_trusted", "web_no_trusted_config"):
        followups = [
            ("Extract Key Metrics", "List the concrete metrics, numbers, and evaluation criteria related to this."),
            ("Deep Dive Details", "Elaborate further with technical implementation details on your last answer."),
            ("Verify via Web", "Cross-check and expand on this using trusted web sources."),
        ]
        f_cols = st.columns(len(followups))
        for f_idx, (label, prompt_text) in enumerate(followups):
            if f_cols[f_idx].button(label, key=f"followup_{msg_id}_{f_idx}", use_container_width=True):
                st.session_state.pending_prompt = prompt_text
                st.rerun()


def _get_step_status_svg(status: str) -> str:
    if status == "done":
        return svg_icon("check", 12)
    elif status == "running":
        return '<span class="nr-dot"></span>'
    elif status == "blocked":
        return svg_icon("shield_alert", 12)
    elif status == "skipped":
        return "–"
    return "·"


def _build_trace_html(steps: List[dict], title: str = "Live LangGraph Pipeline") -> str:
    cards = []
    for s in steps:
        badge_inner = _get_step_status_svg(s["status"])
        ms_val = s.get("ms")
        time_html = f'<div class="nr-step-time">{ms_val} ms</div>' if isinstance(ms_val, (int, float)) else ""
        cards.append(
            f'<div class="nr-step-node {s["status"]}">'
            f'<div class="nr-step-badge">{badge_inner}</div>'
            f'<div>'
            f'<div class="nr-step-name">{html.escape(s["name"])}</div>'
            f'<div class="nr-step-desc">{html.escape(s["desc"])}</div>'
            f'{time_html}'
            f'</div>'
            f'</div>'
        )
    return (
        f'<div class="nr-trace">'
        f'<div class="nr-trace-head">'
        f'<span class="nr-trace-title">{svg_icon("git_branch", 14)} {html.escape(title)}</span>'
        f'</div>'
        f'<div class="nr-stepper-grid">{"".join(cards)}</div>'
        f'</div>'
    )


def render_workflow_trace(placeholder, steps: List[dict]):
    with placeholder.container():
        st.markdown(_build_trace_html(steps), unsafe_allow_html=True)


def _extract_domain_labels(sources: List[str], source_type: str) -> List[str]:
    labels = []
    for s in sources:
        if source_type in ("rag", "summary"):
            if s.startswith("PDF:"):
                part     = s[4:].strip()
                filename = part.split("(")[0].strip()
                if filename and filename not in labels:
                    labels.append(filename)
        elif source_type in ("web", "web_no_trusted", "web_no_trusted_config"):
            if s.startswith("Web:"):
                part = s[4:].strip()
                url  = part[part.rfind("(") + 1 : part.rfind(")")] if "(" in part else part
                d    = domain_from_url(url)
                if d and d not in labels:
                    labels.append(d)
    return labels


def render_knowledge_vault():
    """Dedicated Knowledge Vault view: corpus telemetry, document list & live vector dry-run."""
    pdf_files = _get_kb_pdfs()
    chunk_count = _get_chroma_chunk_count()
    total_bytes = sum(os.path.getsize(os.path.join(KNOWLEDGE_BASE_DIR, f)) for f in pdf_files) if pdf_files else 0

    st.markdown(
        f"""
        <div class="nr-kpi-grid">
          <div class="nr-kpi-card">
            <div class="nr-kpi-label">{svg_icon("file", 13)} Documents</div>
            <div class="nr-kpi-val">{len(pdf_files)}</div>
            <div class="nr-kpi-sub">{_format_bytes(total_bytes)} total on disk</div>
          </div>
          <div class="nr-kpi-card">
            <div class="nr-kpi-label">{svg_icon("database", 13)} Vector Chunks</div>
            <div class="nr-kpi-val">{chunk_count}</div>
            <div class="nr-kpi-sub">Chunk size {CHUNK_SIZE} · Overlap {CHUNK_OVERLAP}</div>
          </div>
          <div class="nr-kpi-card">
            <div class="nr-kpi-label">{svg_icon("cpu", 13)} Embedding Model</div>
            <div class="nr-kpi-val" style="font-size:1.05rem; padding-top:6px;">MiniLM-L6-v2</div>
            <div class="nr-kpi-sub">384-dim dense cosine index</div>
          </div>
          <div class="nr-kpi-card">
            <div class="nr-kpi-label">{svg_icon("sliders", 13)} Retrieval Policy</div>
            <div class="nr-kpi-val">Top-{RETRIEVAL_K}</div>
            <div class="nr-kpi-sub">Threshold ≥ {RETRIEVAL_THRESHOLD}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1], gap="medium")

    with col_left:
        with st.container(border=True, key="vault_docs_panel"):
            st.markdown(
                f'<div class="nr-card-head"><span class="nr-card-label">{svg_icon("file", 14)} Stored PDF Corpus</span></div>',
                unsafe_allow_html=True,
            )
            if not pdf_files:
                st.info("No PDFs in the knowledge base yet. Upload documents from the sidebar.")
            else:
                for i, pdf in enumerate(pdf_files):
                    fpath = os.path.join(KNOWLEDGE_BASE_DIR, pdf)
                    fsize = _format_bytes(os.path.getsize(fpath))
                    c1, c2 = st.columns([5, 1], vertical_alignment="center")
                    c1.markdown(
                        f'<div class="nr-list-item">'
                        f'<span class="nr-list-icon">{svg_icon("file", 14)}</span>'
                        f'<span class="nr-list-name">{html.escape(pdf)}</span>'
                        f'<span class="nr-list-meta">{fsize}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if c2.button("✕", key=f"vault_del_{i}_{pdf}", help=f"Delete {pdf}"):
                        os.remove(fpath)
                        st.session_state.saved_pdf_names.discard(pdf)
                        st.rerun()
            st.write("")
            if st.button("Rebuild Vector Index", key="vault_rebuild_btn", type="primary", use_container_width=True):
                _trigger_index_pdfs()
                st.rerun()

    with col_right:
        with st.container(border=True, key="vault_probe_panel"):
            st.markdown(
                f'<div class="nr-card-head"><span class="nr-card-label">{svg_icon("search", 14)} Semantic Retrieval Probe</span></div>',
                unsafe_allow_html=True,
            )
            st.caption("Test ChromaDB vector matching directly without calling the LLM.")
            probe_q = st.text_input("Probe query", placeholder="Enter keywords or a test question…", label_visibility="collapsed", key="vault_probe_input")
            if probe_q.strip():
                vs = get_vectorstore()
                if vs is None:
                    st.warning("Vector store is empty. Index documents first.")
                else:
                    try:
                        hits = vs.similarity_search_with_relevance_scores(probe_q.strip(), k=RETRIEVAL_K)
                        details = [
                            {
                                "label": _normalize_source_label(doc),
                                "snippet": doc.page_content.strip()[:360],
                                "kind": "rag",
                                "score": float(score),
                            }
                            for doc, score in hits
                        ]
                        st.html(render_evidence_cards_html(details))
                    except Exception as exc:
                        st.error(f"Probe failed: {exc}")


def render_pipeline_trust_view():
    """Dedicated LangGraph topology visualizer and trusted-domain policy console."""
    source_mode = st.session_state.get("source_mode", "hybrid")
    last_src_type = None
    for msg in reversed(st.session_state.get("messages", [])):
        if msg.get("role") == "assistant" and msg.get("source_type"):
            last_src_type = msg.get("source_type")
            break

    components.html(build_langgraph_svg(source_mode, last_src_type), height=292)
    st.write("")

    with st.container(border=True, key="trust_console_panel"):
        trusted_domains = load_trusted_sources()
        st.markdown(
            f'<div class="nr-card-head">'
            f'<span class="nr-card-label">{svg_icon("shield_check", 14)} Domain Whitelist Governance</span>'
            f'<span class="nr-pill {"ok" if trusted_domains else "err"}">{len(trusted_domains)} trusted</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption("Tavily web search results are strictly filtered against these domains (subdomains included).")

        presets = ["arxiv.org", "who.int", "nature.com", "docs.python.org", "nist.gov", "wikipedia.org"]
        st.markdown('<div style="font-size:0.75rem; color:var(--text-muted); margin-bottom:6px;">Quick-add research presets:</div>', unsafe_allow_html=True)
        p_cols = st.columns(len(presets))
        for idx, dom in enumerate(presets):
            already = dom in trusted_domains
            if p_cols[idx].button(
                f"{'✓ ' if already else '+ '}{dom}",
                key=f"preset_dom_{dom}",
                disabled=already,
                use_container_width=True,
            ):
                trusted_domains.append(dom)
                save_trusted_sources(trusted_domains)
                st.toast(f"Whitelisted {dom}")
                st.rerun()

        if trusted_domains:
            st.write("")
            for i, dom in enumerate(trusted_domains):
                c1, c2 = st.columns([6, 1], vertical_alignment="center")
                c1.markdown(
                    f'<div class="nr-list-item">'
                    f'<span class="nr-list-icon ok">{svg_icon("globe", 13)}</span>'
                    f'<span class="nr-list-name">{html.escape(dom)}</span>'
                    f'<span class="nr-list-meta">*.{html.escape(dom)} allowed</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if c2.button("Remove", key=f"pipe_rm_dom_{i}", use_container_width=True):
                    save_trusted_sources([d for j, d in enumerate(trusted_domains) if j != i])
                    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    render_sidebar()
    render_header()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "pending_view_switch" in st.session_state:
        st.session_state["workspace_view"] = st.session_state.pop("pending_view_switch")

    view = st.segmented_control(
        "Workspace View",
        options=["Research Chat", "Knowledge Vault", "Pipeline & Trust"],
        default="Research Chat",
        key="workspace_view",
        label_visibility="collapsed",
    )
    if not view:
        view = "Research Chat"

    if view == "Knowledge Vault":
        render_knowledge_vault()
        return

    if view == "Pipeline & Trust":
        render_pipeline_trust_view()
        return

    # ── Research Chat View ────────────────────────────────────────────────────
    if not st.session_state.messages:
        render_empty_state()
    else:
        total_msgs = len(st.session_state.messages)
        for idx, msg in enumerate(st.session_state.messages):
            render_message(
                role=msg["role"],
                content=msg["content"],
                source=msg.get("source"),
                source_type=msg.get("source_type"),
                domain_list=msg.get("domain_list"),
                source_details=msg.get("source_details"),
                trace_steps=msg.get("trace_steps"),
                elapsed_ms=msg.get("elapsed_ms"),
                msg_id=idx,
                is_latest=(idx == total_msgs - 1),
            )

    user_input = st.chat_input("Ask about your documents, request a summary, or search trusted web…")
    pending_prompt = st.session_state.pop("pending_prompt", None)
    question = user_input or pending_prompt

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        safe_q = html.escape(question).replace("\n", "<br>")
        st.markdown(
            f'<div class="nr-user-row"><div class="nr-user-bubble">{safe_q}</div></div>',
            unsafe_allow_html=True,
        )

        trace_placeholder = st.empty()
        source_mode       = st.session_state.get("source_mode", "hybrid")
        summary_intent    = is_summary_intent(question)

        if summary_intent:
            steps = [
                {"name": "Intent Router", "desc": "Summary intent detected",         "status": "done", "ms": 2},
                {"name": "Summarizer",    "desc": "Loading & synthesizing full PDFs", "status": "running"},
            ]
        elif source_mode == "docs_only":
            steps = [
                {"name": "Intent Router", "desc": "Grounded Q&A route",            "status": "done", "ms": 2},
                {"name": "Retrieval",     "desc": "Searching ChromaDB vectors",      "status": "running"},
                {"name": "Synthesis",     "desc": "Composing grounded response",     "status": "pending"},
            ]
        else:
            steps = [
                {"name": "Intent Router", "desc": "Hybrid Q&A route",              "status": "done", "ms": 2},
                {"name": "Retrieval",     "desc": "Searching ChromaDB vectors",      "status": "running"},
                {"name": "Web Search",    "desc": "Querying Tavily engine",          "status": "pending"},
                {"name": "Trust Policy",  "desc": "Enforcing domain whitelist",      "status": "pending"},
                {"name": "Synthesis",     "desc": "Composing grounded response",     "status": "pending"},
            ]

        render_workflow_trace(trace_placeholder, steps)

        conversation_history = st.session_state.messages[-(HISTORY_WINDOW + 1):-1]
        trusted_domains      = load_trusted_sources()

        t_start = time.perf_counter()
        t_node  = t_start
        result: dict = {}

        try:
            app = build_graph()
            initial_state = {
                "question":        question,
                "history":         conversation_history,
                "trusted_domains": trusted_domains,
                "source_mode":     source_mode,
                "is_summary":      summary_intent,
                "preferred_model": st.session_state.get("selected_model") or st.session_state.get("preferred_model") or DEFAULT_MODEL,
            }

            for event in app.stream(initial_state):
                now = time.perf_counter()
                node_ms = max(1, int((now - t_node) * 1000))
                t_node = now

                for node_name, delta in event.items():
                    if isinstance(delta, dict):
                        result.update(delta)

                    if node_name == "summarize":
                        steps[1]["status"] = "done"
                        steps[1]["ms"] = node_ms
                    elif node_name == "retrieve":
                        steps[1]["status"] = "done"
                        steps[1]["ms"] = node_ms
                        if source_mode == "docs_only":
                            steps[2]["status"] = "running"
                        elif delta.get("needs_web_search"):
                            steps[2]["status"] = "running"
                        else:
                            steps[2]["status"] = "skipped"
                            steps[3]["status"] = "skipped"
                            steps[4]["status"] = "running"
                    elif node_name == "web_search":
                        stype = delta.get("source_type", "web")
                        steps[2]["status"] = "blocked" if stype == "web_no_trusted_config" else "done"
                        steps[2]["ms"] = node_ms
                        steps[3]["status"] = "blocked" if stype in ("web_no_trusted", "web_no_trusted_config") else "done"
                        steps[4]["status"] = "running"
                    elif node_name == "generate":
                        gen_idx = 2 if source_mode == "docs_only" else 4
                        steps[gen_idx]["status"] = "done"
                        steps[gen_idx]["ms"] = node_ms

                    render_workflow_trace(trace_placeholder, steps)

            total_ms = int((time.perf_counter() - t_start) * 1000)
            source_type = result.get("source_type", "rag")

            if result and result.get("answer"):
                answer         = result["answer"]
                sources        = result.get("sources") or _build_source_summary(result.get("documents", []))
                source_text    = ("Sources:\n" + "\n".join(f"  {s}" for s in sources)) if sources else None
                domain_list    = _extract_domain_labels(sources, source_type)
                source_details = result.get("source_details") or []

                st.session_state.messages.append({
                    "role":           "assistant",
                    "content":        answer,
                    "source":         source_text,
                    "source_type":    source_type,
                    "domain_list":    domain_list,
                    "source_details": source_details,
                    "trace_steps":    steps,
                    "elapsed_ms":     total_ms,
                })
            else:
                st.session_state.messages.append({
                    "role":    "assistant",
                    "content": "Could not generate an answer. Please try again.",
                })

        except Exception as e:
            st.session_state.messages.append({
                "role":    "assistant",
                "content": f"Execution error: {str(e)}",
            })

        trace_placeholder.empty()
        st.rerun()


if __name__ == "__main__":
    main()
