import json
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

import streamlit as st
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from backend.btw_handler import handle_btw
from backend.paper_loader import load_arxiv, load_document, load_webpage
from backend.rag_graph import RagState, build_graph
from backend.vector_store import add_paper, list_papers


st.set_page_config(page_title="Papper", page_icon="📚", layout="centered")

@st.cache_resource
def get_graph():
    """
    Build the RAG LangGraph once per Streamlit process and cache it.

    Wrapped in `st.cache_resource` because `build_graph` opens a SQLite
    connection for the checkpointer — re-building on every rerun would leak
    connections and rewire the graph on each user interaction. Streamlit's
    resource cache reuses the same compiled graph across all sessions in
    this process.
    """
    return build_graph()

SESSION_FILE = Path("session.json")
_rename_llm = ChatOpenAI(model="gpt-5-mini")

def load_sessions()-> dict:
    """
    Read the on-disk session metadata index.

    Returns an empty dict when the file doesn't exist yet (first run) or is
    corrupt, so first-time users don't need any bootstrapping. The graph's
    conversation history lives in the SQLite checkpointer keyed by
    `thread_id`; this JSON only holds sidebar metadata (name, created_at,
    is_named), which is why a plain file is enough.
    """
    try:
        return json.loads(SESSION_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def save_sessions(sessions_metadata: dict)->None:
    """
    Persist the session metadata index back to `session.json`.

    Called after any sidebar-visible change (new session, rename) so the
    sidebar looks consistent across reruns and browser refreshes.
    """
    SESSION_FILE.write_text(json.dumps(sessions_metadata, indent=2), encoding="utf-8")


def _serialize_state(values: dict) -> dict:
    """
    Convert a LangGraph state dict into a JSON-safe snapshot for the UI.

    The raw state contains rich objects (LangChain messages, LangChain
    Documents) that `st.json` cannot render directly. This helper truncates
    long content to 300 chars per item so the expander stays readable, and
    extracts just the fields the user cares about seeing while debugging a
    turn (message type + preview, doc content preview + metadata).

    Called after every assistant turn so the "📊 Graph state" expander in
    the chat can show what actually happened inside the graph.
    """
    out = {}
    for k, v in values.items():
        if k == "messages":
            out[k] = [
                {
                    "type": type(m).__name__,
                    "content": (
                        m.content[:300]
                        if isinstance(m.content, str)
                        else repr(m.content)[:300]
                    ),
                }
                for m in (v or [])
            ]
        elif k == "retrieved_docs":
            out[k] = [
                {"content": d.page_content[:300], "metadata": d.metadata}
                for d in (v or [])
            ]
        else:
            out[k] = v
    return out

def generate_session_name(first_message: str) -> str:
    """
    Ask a small LLM to generate a 3-5 word title for a chat session, based
    on the user's very first message in that session.

    The title is what shows up in the sidebar's Sessions list, so a
    descriptive name (e.g. "Attention Mechanism Comparison") is much easier
    to navigate than a UUID. On any failure we quietly return the default
    "New Session" — the title is a nice-to-have, not something worth
    breaking the chat flow over.

    First message is truncated to 500 chars because titles only need the
    gist and shorter prompts keep this call fast and cheap.
    """
    try:
        response = _rename_llm.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Generate a concise 3-5 word title for a research chat session "
                        "based on the user's first message. Return only the title, "
                        "no punctuation at the end, no quotes."
                    ),
                },
                {"role": "user", "content": first_message[:500]},
            ]
        )
        content = response.content
        if isinstance(content, str):
            return content.strip() or "New Session"
        return str(content).strip() or "New Session"
    except Exception:
        return "New Session"


def maybe_rename_session(session_id: str, first_message: str) -> None:
    """
    Assign an LLM-generated title to a session, but only once — on its
    very first user message.

    The `is_named` flag prevents re-titling on every message (which would
    be both wasteful and jarring — the sidebar entry would keep changing).
    Called from the chat-input handler right after we detect that this is
    the session's first message.
    """
    if st.session_state.sessions_meta.get(session_id, {}).get("is_named"):
        return
    name = generate_session_name(first_message)
    st.session_state.sessions_meta[session_id]["name"] = name
    st.session_state.sessions_meta[session_id]["is_named"] = True
    save_sessions(st.session_state.sessions_meta)


def create_session() -> str:
    """
    Create a fresh chat session and register it across all persistence
    layers.

    Assigns a UUID (used as both the sidebar key and the LangGraph
    `thread_id`), seeds the sidebar metadata with a placeholder name, and
    initializes the in-memory chats/turns dicts so subsequent code can
    read them without existence checks.

    Returns the new session id so the caller can immediately activate it.
    """
    sid = str(uuid.uuid4())
    st.session_state.sessions_meta[sid] = {
        "id": sid,
        "name": "New Session",
        "created_at": datetime.now().isoformat(),
        "is_named": False,
    }
    save_sessions(st.session_state.sessions_meta)
    st.session_state.chats[sid] = [] # chat history
    st.session_state.turns[sid] = 0 # how many conversations(input+output = turn)
    return sid

def load_session_chats(session_id: str) -> list[dict]:
    """
    Rebuild the visible chat transcript for a session from the LangGraph
    checkpointer.

    Needed on session switches or after a browser refresh: the in-memory
    `st.session_state.chats` dict only holds sessions touched in the
    current process, but the SQLite checkpointer has the full history for
    every session. We walk the persisted messages, keep only human/AI
    messages (tool messages don't belong in the UI), and reconstruct the
    turn counter so the "Graph state · turn N" expander labels stay
    correct.

    Any error swallows to an empty list so a corrupt session can't crash
    the whole app.
    """
    config: RunnableConfig = {"configurable": {"thread_id": session_id}}
    try:
        state = graph.get_state(config)
        if not state or not state.values:
            return []
        chats = []
        turn = 0
        for msg in state.values.get("messages", []):
            type_name = type(msg).__name__
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            if type_name == "HumanMessage":
                chats.append({"role": "user", "content": content})
            elif type_name in ("AIMessage", "AIMessageChunk"):
                turn += 1
                chats.append({"role": "assistant", "content": content, "turn": turn, "graph_state": {}})
        return chats
    except Exception:
        return []

def switch_session(session_id: str) -> None:
    """
    Make `session_id` the active session, lazily rehydrating its state.

    Rehydration happens only on first access per process: we call
    `load_session_chats` to rebuild the transcript from the checkpointer,
    and re-derive the turn counter from the number of assistant messages.
    Once populated, subsequent switches back to the same session are cheap
    dict lookups.
    """
    st.session_state.active_session_id = session_id
    if session_id not in st.session_state.chats:
        st.session_state.chats[session_id] = load_session_chats(session_id)
    if session_id not in st.session_state.turns:
        turn_count = sum(1 for m in st.session_state.chats[session_id] if m["role"] == "assistant")
        st.session_state.turns[session_id] = turn_count


graph = get_graph()

# ── Bootstrap ──────────────────────────────────────────────────────────────────
# Initialize Streamlit's per-browser session state on first script run.
#
# Streamlit re-executes this whole script top-to-bottom on every interaction,
# so any dict/set/counter we want to survive between reruns must live inside
# `st.session_state`. This block seeds `sessions_meta` (loaded from disk),
# plus empty `chats` and `turns` maps, and picks a default active session:
# either the most recently created one (returning users) or a freshly
# created one (first-time users) — so the chat area is never empty on load.
if "sessions_meta" not in st.session_state:
    st.session_state.sessions_meta = load_sessions()
if "chats" not in st.session_state:
    st.session_state.chats = {}
if "turns" not in st.session_state:
    st.session_state.turns = {}
if "active_session_id" not in st.session_state:
    if st.session_state.sessions_meta:
        latest = max(
            st.session_state.sessions_meta.values(),
            key=lambda s: s["created_at"],
        )
        switch_session(latest["id"])
    else:
        sid = create_session()
        st.session_state.active_session_id = sid

active_sid = st.session_state.active_session_id

# ── Sidebar ────────────────────────────────────────────────────────────────────
# Render the left sidebar: session switcher on top, document loaders below.
#
# Everything the user needs *around* the chat lives here — starting a new
# session, jumping between existing sessions, and adding source material
# (files, URLs, ArXiv papers). Keeping all of this in the sidebar leaves
# the main column dedicated to the chat, which is the primary surface.
# Widget keys are scoped by `active_sid` so uploader/input widgets reset
# correctly when the user switches sessions.
with st.sidebar:
    if st.button("+ New Chat", use_container_width=True):
        new_sid = create_session()
        st.session_state.active_session_id = new_sid
        active_sid = new_sid
        st.rerun()
    st.divider()
    st.markdown("## 💬 Sessions")

    sorted_sessions = sorted(
        st.session_state.sessions_meta.values(),
        key=lambda s: s["created_at"],
        reverse=True,
    )
    for session in sorted_sessions:
        sid = session["id"]
        is_active = sid == st.session_state.active_session_id
        btn_type = "primary" if is_active else "secondary"
        if st.button(
            session["name"],
            key=f"sess_{sid}",
            use_container_width=True,
            type=btn_type,
        ):
            if not is_active:
                switch_session(sid)
                st.rerun()

    st.divider()
    st.markdown("## 📄 Documents")

    # ── Section 1: File upload ─────────────────────────────────────────────────
    # Ingest PDF / TXT / Markdown uploads into the current session's vector
    # store.
    #
    # Each uploaded file is written to a NamedTemporaryFile (needed because
    # the loaders read from disk paths, not in-memory buffers), routed
    # through `load_document` for extension-based parsing + chunking, then
    # added to Qdrant under the active session's collection. A per-session
    # `processed_files_{sid}` set in `st.session_state` prevents accidental
    # re-ingestion when the user clicks "Add Files" twice with the same
    # upload widget. The tempfile is always cleaned up in `finally`, even
    # on failure, so we don't leak files across reruns.
    st.markdown("**Upload Files**")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or Markdown",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
        key=f"uploader_{active_sid}",
        label_visibility="collapsed",
    )
    if st.button("Add Files", use_container_width=True, key="btn_add_files"):
        if uploaded_files:
            processed_key = f"processed_files_{active_sid}"
            if processed_key not in st.session_state:
                st.session_state[processed_key] = set()
            with st.spinner("Processing files…"):
                for f in uploaded_files:
                    if f.name in st.session_state[processed_key]:
                        st.info(f"Already loaded: {f.name}")
                        continue
                    suffix = Path(f.name).suffix
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(f.read())
                            tmp_path = tmp.name
                        docs = load_document(tmp_path)
                        for doc in docs:
                            doc.metadata["title"] = Path(f.name).stem
                        add_paper(docs, active_sid)
                        st.session_state[processed_key].add(f.name)
                        st.success(f"Added: {f.name}")
                    except Exception as e:
                        st.error(f"Failed: {f.name} — {e}")
                    finally:
                        if tmp_path:
                            Path(tmp_path).unlink(missing_ok=True)
            st.rerun()
        else:
            st.warning("No files selected.")

    # ── Section 2: Web URL loader ──────────────────────────────────────────────
    # Ingest one or more web pages by URL into the session's vector store.
    #
    # The text area accepts a newline-separated list so users can bulk-load
    # related pages without repeated button clicks. Each URL is processed
    # independently — one failure doesn't block the rest — and per-URL
    # outcomes are surfaced via `st.success`/`st.error` so the user knows
    # exactly which ones landed.
    st.markdown("**Web Pages**")
    url_input = st.text_area(
        "URLs (one per line)",
        key=f"url_area_{active_sid}",
        height=80,
        label_visibility="collapsed",
        placeholder="https://example.com/paper",
    )
    if st.button("Load URLs", use_container_width=True, key="btn_load_urls"):
        urls = [u.strip() for u in url_input.splitlines() if u.strip()]
        if urls:
            with st.spinner("Loading web pages…"):
                for url in urls:
                    try:
                        docs = load_webpage(url)
                        add_paper(docs, active_sid)
                        st.success(f"Loaded: {url[:60]}")
                    except Exception as e:
                        st.error(f"Failed: {url[:60]} — {e}")
            st.rerun()
        else:
            st.warning("Enter at least one URL.")

    # ── Section 3: ArXiv loader ────────────────────────────────────────────────
    # Ingest an ArXiv paper by either bare ID (e.g. `1706.03762`) or title
    # phrase (e.g. `Attention Is All You Need`).
    #
    # The underlying `load_arxiv` helper handles both shapes: it looks for
    # an ArXiv-ID pattern first, and falls back to the ArXiv title-search
    # Atom API if not found. A single input field for both entry modes
    # avoids the friction of a mode toggle for a feature that's used
    # infrequently by any given user.
    st.markdown("**ArXiv Papers**")
    arxiv_title = st.text_input(
        "Paper title or ArXiv ID",
        key=f"arxiv_input_{active_sid}",
        label_visibility="collapsed",
        placeholder="1706.03762  or  Attention Is All You Need",
    )
    if st.button("Load ArXiv Paper", use_container_width=True, key="btn_load_arxiv"):
        if arxiv_title.strip():
            with st.spinner("Loading from ArXiv…"):
                try:
                    docs = load_arxiv(arxiv_title.strip())
                    add_paper(docs, active_sid)
                    loaded_title = docs[0].metadata.get("title") if docs else arxiv_title.strip()
                    st.success(f"Loaded: {loaded_title}")
                except Exception as e:
                    st.error(f"Failed: {e}")
            st.rerun()
        else:
            st.warning("Enter a paper title or ArXiv ID.")

    # ── Loaded Documents list ──────────────────────────────────────────────────
    # Show which documents are currently indexed for the active session.
    #
    # Titles come from `list_papers`, which reads distinct `metadata.title`
    # values from the session's Qdrant collection — that's why every
    # chunker in `paper_loader` stamps a title first. This list gives users
    # quick confirmation that their upload actually landed and reminds them
    # what the RAG agent has to work with when they're asking questions.
    st.divider()
    st.markdown("### Loaded Documents")
    try:
        doc_titles = list_papers(active_sid)
    except Exception:
        doc_titles = None
    if doc_titles is None:
        st.caption("Could not load document list — try refreshing.")
    elif doc_titles:
        for title in doc_titles:
            st.markdown(f"- {title}")
    else:
        st.caption("No documents loaded yet.")


# ── Page header ────────────────────────────────────────────────────────────────
# Render the top-of-page title and a one-line explainer of what the app does.
#
# This is the first thing a new user sees, so it acts as inline onboarding:
# the three headline capabilities (ask questions, verify claims, web search)
# and a nudge to upload documents in the sidebar. Kept intentionally short
# so it doesn't push the chat below the fold on smaller viewports.
st.title("📚 Papeer — Research Paper Assistant")
st.markdown(
    "🔍 **Ask questions** from your uploaded papers &nbsp;·&nbsp; "
    "✅ **Verify claims** against recent literature &nbsp;·&nbsp; "
    "🌐 **Search the web** for the latest findings\n\n"
    "> Upload documents in the sidebar and start chatting below."
)
st.divider()

# ── Chat display ───────────────────────────────────────────────────────────────
# Replay the active session's transcript on every rerun.
#
# Streamlit's execution model reruns this script top-to-bottom for every
# interaction, so nothing on screen persists automatically — this loop is
# what makes prior turns stay visible after a click, a page refresh, or a
# session switch. For assistant turns we also expose the per-turn graph
# state snapshot in a collapsed expander, which is useful for debugging
# routing decisions and retrieval quality without leaving the UI.
for msg in st.session_state.chats.get(active_sid, []):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            with st.expander(f"📊 Graph state · turn {msg['turn']}", expanded=False):
                st.json(msg["graph_state"])

# ── Chat input ─────────────────────────────────────────────────────────────────
# Handle a new user message: either the `/btw` side channel or the main
# RAG graph turn.
#
# Two paths:
#   - `/btw ...`: off-topic side channel routed through `handle_btw`. Its
#     output is streamed but *not* saved to the session transcript or the
#     checkpointer, so it never contaminates the research history.
#   - anything else: the normal RAG path. We seed `input_state` with the
#     full initial `RagState`, stream the answer chunk-by-chunk from
#     `graph.stream(..., stream_mode="messages")`, snapshot the final
#     graph state into the transcript for the "📊 Graph state" expander,
#     and (only on the very first message of the session) kick off an
#     LLM-generated session title so the sidebar entry becomes meaningful.
#
# Session-first-message detection is deliberately done *before* appending
# the user message to `st.session_state.chats`, so `maybe_rename_session`
# sees an accurate "is this really the first message" flag.
if prompt := st.chat_input("Ask about your papers, verify a claim, or search the web…"):
    is_btw = prompt.strip().lower().startswith("/btw")

    if is_btw:
        query = prompt.strip()[4:].strip()

        with st.chat_message("user"):
            st.markdown(prompt)
            st.caption("Side channel — not saved to session history.")

        with st.chat_message("assistant"):
            if not query:
                st.markdown("Please add a question after `/btw`, e.g. `/btw What is attention?`")
            else:
                placeholder = st.empty()
                response_text = ""
                for chunk in handle_btw(query):
                    response_text += chunk
                    placeholder.markdown(response_text + "▌")
                placeholder.markdown(response_text)
            st.caption("Side channel — not saved to session history.")

    else:
        if active_sid not in st.session_state.chats:
            st.session_state.chats[active_sid] = []
        if active_sid not in st.session_state.turns:
            st.session_state.turns[active_sid] = 0

        is_first_message = len(st.session_state.chats[active_sid]) == 0

        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chats[active_sid].append({"role": "user", "content": prompt})
        st.session_state.turns[active_sid] += 1
        current_turn = st.session_state.turns[active_sid]

        if is_first_message:
            maybe_rename_session(active_sid, prompt)

        input_state: RagState = {
            "messages": [HumanMessage(content=prompt)],
            "session_id": active_sid,
            "query": prompt,
            "route": None,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "claim_verdict": None,
            "claim_source": None,
            "superseding_papers": [],
            "answer": None,
            "is_relevant": None,
            "rewrite_count": 0,
        }
        config: RunnableConfig = {"configurable": {"thread_id": active_sid}}

        with st.chat_message("assistant"):
            placeholder = st.empty()
            response_text = ""

            for chunk, metadata in graph.stream(input_state, config, stream_mode="messages"):
                if not isinstance(metadata, dict):
                    continue
                if metadata.get("langgraph_node") != "generate_answer":
                    continue
                if not isinstance(chunk, AIMessageChunk):
                    continue
                content = getattr(chunk, "content", None)
                if not content:
                    continue
                if isinstance(content, list):
                    content = "".join(
                        block.get("text", "") if isinstance(block, dict) else str(block)
                        for block in content
                    )
                if content:
                    response_text += content
                    placeholder.markdown(response_text + "▌")

            if not response_text:
                final_values = graph.get_state(config).values
                response_text = final_values.get("answer") or "No response generated."

            placeholder.markdown(response_text)

            final_values = graph.get_state(config).values
            state_snapshot = _serialize_state(final_values)

            with st.expander(f"📊 Graph state · turn {current_turn}", expanded=False):
                st.json(state_snapshot)

        st.session_state.chats[active_sid].append(
            {
                "role": "assistant",
                "content": response_text,
                "graph_state": state_snapshot,
                "turn": current_turn,
            }
        )

        # used for naming the session at the time of first message
        if is_first_message:
            st.rerun()