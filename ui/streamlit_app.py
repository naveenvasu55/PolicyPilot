"""
PolicyPilot chat UI (Streamlit).

Run locally (from the project root):
    API mode (default): start the API first, then the UI
        python -m uvicorn server.app:create_app --factory --port 8000
        python -m streamlit run ui/streamlit_app.py
    Local mode (no API server):
        $env:UI_BACKEND="local"; python -m streamlit run ui/streamlit_app.py

On Streamlit Community Cloud set UI_BACKEND = "local" in the app's secrets.

How Streamlit works (in one paragraph): the whole script re-runs from top to
bottom on every interaction. Anything that must survive a re-run lives in
st.session_state (per browser tab), and expensive objects such as the graph
are created once with @st.cache_resource (shared by all users).
"""

from __future__ import annotations

import hmac
import sys
from pathlib import Path

# Streamlit puts ui/ on the import path, not the project root. Add the root
# so `import core`, `import graph` ... work both locally and on the cloud.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from core.settings import get_settings  # noqa: E402
from core.tracing import configure_tracing  # noqa: E402
from ui.backend import STEP_LABELS, ApiBackend, BackendError, LocalBackend, new_thread_id  # noqa: E402

EXAMPLES = [
    "How many weeks of parental leave does a primary caregiver get?",
    "Can a G5 employee fly business class on a 12-hour flight?",
    "What is the daily meal allowance for domestic travel?",
    "Who approves a purchase of $50,000?",
    "I found a personal data breach. Who do I tell, and by when?",
    "Does the company provide pet insurance?",
]

st.set_page_config(page_title="PolicyPilot", page_icon="📘", layout="centered")
settings = get_settings()


# ---------------------------------------------------------------------------
# Backend: created once per server process and shared by all sessions
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the policy index...")
def get_backend():
    configure_tracing(settings)
    if settings.ui_backend == "api":
        key = settings.api_key.get_secret_value() if settings.api_key else None
        return ApiBackend(settings.api_url, key)
    return LocalBackend.create(settings)


# ---------------------------------------------------------------------------
# Password gate (protects your OpenAI credits on a public link)
# ---------------------------------------------------------------------------
def password_ok() -> bool:
    if settings.app_password is None or st.session_state.get("authenticated"):
        return True
    st.title("📘 PolicyPilot")
    with st.form("login"):
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Enter"):
            # compare_digest: constant-time comparison, no timing leaks
            if hmac.compare_digest(password, settings.app_password.get_secret_value()):
                st.session_state.authenticated = True
                st.rerun()
            st.error("Wrong password.")
    return False


def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for c in citations:
            status = "" if c["status"] == "Current" else f" · **{c['status'].upper()}**"
            st.markdown(f"**[{c['ref']}] {c['policy_id']}** {c['policy_title']} · v{c['version']}"
                        f"{status} · section {c['section']} · page {c['pages']}")


def render_answer(msg: dict) -> None:
    st.markdown(msg["content"])
    if msg.get("outcome") == "unverified":
        st.caption("⚠️ The answer could not be fully verified against the sources.")
    render_citations(msg.get("citations", []))
    if msg.get("meta"):
        st.caption(msg["meta"])


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
if not password_ok():
    st.stop()

try:
    backend = get_backend()
except Exception as exc:   # e.g. missing OPENAI_API_KEY in local mode
    st.error(f"PolicyPilot could not start: {exc}")
    st.stop()

# Per-tab state: one conversation thread, its messages, a question counter
state = st.session_state
state.setdefault("thread_id", new_thread_id())
state.setdefault("messages", [])
state.setdefault("questions_used", 0)

# --- Sidebar ---
with st.sidebar:
    st.header("📘 PolicyPilot")
    st.write("Answers questions about the (fictional) Halcyon Freight & Logistics policy "
             "compendium, with citations to policy, section and page.")
    health = backend.status()
    st.caption(f"Mode: **{backend.name}** · {health.detail}")
    if health.ok:
        st.caption(f"Index: {health.chunks:,} chunks / {health.vectors:,} vectors ✅")
    else:
        st.warning(f"Index not ready: {health.chunks:,} chunks / {health.vectors:,} vectors. "
                   "Answers may be weaker (or unavailable).")

    st.subheader("Try an example")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            state.pending_question = example

    st.divider()
    if st.button("🗑️ New conversation", use_container_width=True):
        state.thread_id = new_thread_id()
        state.messages = []
        st.rerun()
    st.caption(f"Questions this session: {state.questions_used} / {settings.max_questions_per_session}")

st.title("Ask about company policies")

# --- Conversation so far ---
for msg in state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_answer(msg)
        else:
            st.markdown(msg["content"])

# --- New question (typed, or an example button) ---
question = st.chat_input("e.g. How long is parental leave in the Netherlands?",
                         max_chars=settings.max_question_chars)
question = question or state.pop("pending_question", None)

if question:
    if state.questions_used >= settings.max_questions_per_session:
        st.warning("You've reached the question limit for this session. Refresh the page later.")
        st.stop()
    state.questions_used += 1
    state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        result = None
        try:
            # Live progress: one line per graph step
            with st.status("Thinking...", expanded=False) as status:
                for event in backend.ask(question, state.thread_id):
                    if event.kind == "step":
                        label = STEP_LABELS.get(event.data["node"], event.data["node"])
                        status.update(label=label + "...")
                        status.write(f"✓ {label}")
                    elif event.kind == "answer":
                        result = event.data
                status.update(label="Done", state="complete")
        except BackendError as exc:
            st.error(str(exc))
        except Exception:
            st.error("Something went wrong while answering. Please try again.")

        if result:
            usage = result["usage"]
            msg = {
                "role": "assistant",
                "content": result["answer"],
                "outcome": result["outcome"],
                "citations": result["citations"],
                "meta": f"{result['latency_ms'] / 1000:.1f}s · "
                        f"{usage['input_tokens'] + usage['output_tokens']:,} tokens",
            }
            state.messages.append(msg)
            render_answer(msg)
