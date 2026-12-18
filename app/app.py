"""FinSight RAG: ask questions about Microsoft's and NVIDIA's FY2026 10-K reports.

Run locally:   streamlit run app/app.py
Every answer is generated only from the reports and cites its sources by report and page.
"""
import logging
import os
import sys
from pathlib import Path

# Make src/ importable without installing the package (Streamlit Cloud runs this file directly).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

# On Streamlit Community Cloud the API key comes from the app's Secrets settings; locally
# it comes from .env. It must be in the environment before finsight.config is imported.
try:
    if "ANTHROPIC_API_KEY" in st.secrets:
        os.environ.setdefault("ANTHROPIC_API_KEY", st.secrets["ANTHROPIC_API_KEY"])
except Exception:  # noqa: BLE001 - no secrets file when running locally
    pass

import pandas as pd  # noqa: E402

from finsight.app_support import (  # noqa: E402
    COMPANY_CHOICES, SAMPLE_QUESTIONS, SESSION_LIMIT, DailyCounter, load_samples, to_payload, validate_question,
)
from finsight.config import RERANKER_MODEL  # noqa: E402
from finsight.service import ask, build_pipeline, documents_table  # noqa: E402

SAMPLES_PATH = Path(__file__).parent / "sample_answers.json"
logger = logging.getLogger("finsight.app")

st.set_page_config(page_title="FinSight RAG", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Loading the reports and models (first start takes a minute)...")
def get_pipeline():
    return build_pipeline()


@st.cache_resource
def get_daily_counter():
    return DailyCounter()          # shared by every visitor of this server


@st.cache_data
def get_samples():
    return load_samples(SAMPLES_PATH)


# --- sidebar -----------------------------------------------------------------
with st.sidebar:
    st.header("Reports")
    st.dataframe(pd.DataFrame(documents_table()), hide_index=True, width="stretch")
    st.caption("The two fiscal years end on different dates; comparisons state each one.")
    company_label = st.radio("Ask about", list(COMPANY_CHOICES), index=0,
                             help="'Both companies' lets the question decide; comparisons search each report separately.")
    show_details = st.toggle("Show retrieval details", value=False)
    st.divider()
    st.caption(f"Reranker: {RERANKER_MODEL or 'off'} · Answers by Claude Haiku 5.5, only from the reports.")
    questions_used = st.session_state.get("questions_used", 0)
    st.caption(f"Questions this session: {questions_used} / {SESSION_LIMIT}")

# --- header and input ---------------------------------------------------------
st.title("FinSight RAG")
st.write("Ask about Microsoft's and NVIDIA's fiscal 2026 annual reports (Form 10-K). "
         "Every answer comes only from the reports, with the report and page for each fact. "
         "If the reports don't contain the answer, FinSight says so instead of guessing.")

st.write("**Try a sample question** (pre-computed, instant):")
samples = get_samples()
columns = st.columns(3)
for i, sample in enumerate(SAMPLE_QUESTIONS):
    if columns[i % 3].button(sample["label"], width="stretch", key=f"sample_{i}"):
        st.session_state["pending"] = sample

with st.form("ask"):
    question = st.text_input("Or ask your own question",
                             placeholder="e.g. How did NVIDIA's Data Center revenue change in fiscal 2026?")
    submitted = st.form_submit_button("Ask", type="primary")
if submitted:
    st.session_state["pending"] = {"question": question, "company": COMPANY_CHOICES[company_label], "live": True}


# --- answering ------------------------------------------------------------------
def run_live(question: str, company: str | None) -> dict | None:
    """Ask Claude, within the usage limits. Returns a display payload or None."""
    error = validate_question(question)
    if error:
        st.warning(error)
        return None
    if st.session_state.get("questions_used", 0) >= SESSION_LIMIT:
        st.warning(f"This demo allows {SESSION_LIMIT} questions per session. Try the sample questions, "
                   "or run FinSight locally (see the GitHub README).")
        return None
    if not get_daily_counter().try_consume():
        st.warning("The demo's daily question limit has been reached. Please try again tomorrow, "
                   "or use the sample questions.")
        return None
    st.session_state["questions_used"] = st.session_state.get("questions_used", 0) + 1
    try:
        with st.spinner("Searching the reports and writing the answer..."):
            result, rewrite, seconds = ask(get_pipeline(), question, company)
        return to_payload(result, rewrite, seconds)
    except Exception as exc:  # noqa: BLE001 - show a short message; the full traceback goes to the logs
        logger.exception("Answering failed for question %r", question)
        st.error(f"Something went wrong while answering ({type(exc).__name__}). Please try again in a moment.")
        return None


pending = st.session_state.pop("pending", None)
if pending:
    if not pending.get("live") and pending["question"] in samples:
        payload = {**samples[pending["question"]], "precomputed": True}
    else:
        payload = run_live(pending["question"], pending.get("company"))
    if payload:
        st.session_state["last"] = payload


# --- display ----------------------------------------------------------------------
def show(payload: dict) -> None:
    st.subheader(payload["question"])
    if payload.get("error"):
        st.error("The model returned no usable answer for this question.")
        return
    if payload["found"]:
        st.markdown(payload["answer"])
    else:
        st.info("**Not found in the reports.** " + payload["answer"])

    if payload.get("precomputed"):
        st.caption("Pre-computed sample answer (free and instant; generated by the same pipeline).")
    else:
        st.caption(f"{payload.get('seconds')} s · ${payload.get('cost_usd', 0):.4f}")

    if payload["found"]:
        if payload.get("citations_valid"):
            st.success("Citations checked: every cited page exists in the sources, and every number "
                       "appears on its cited page.", icon="✅")
        else:
            issues = payload.get("citation_issues", {})
            details = [f"{u['number']:g} not found on its cited page" for u in issues.get("unsupported_numbers", [])]
            details += [f"cited page not among the sources: {s}" for s in issues.get("invalid_sources", [])]
            st.warning("Citation check found issues: " + "; ".join(details or ["see details"]), icon="⚠️")

    if payload.get("sources"):
        st.markdown("**Sources**: open one to read the passage the answer used.")
        for source in payload["sources"]:
            with st.expander(source["label"]):
                st.text(source["text"])

    if show_details:
        with st.expander("Retrieval details", expanded=True):
            analysis = payload.get("analysis") or {}
            if analysis.get("reasons"):
                st.write("**Question analysis:** " + "; ".join(analysis["reasons"]))
            if payload.get("search_queries"):
                st.write("**Search queries used:**")
                for q in payload["search_queries"]:
                    st.write(f"- {q}")
            if payload.get("calculations"):
                st.write("**Calculator:**")
                for c in payload["calculations"]:
                    st.write(f"- {c}")
            if payload.get("retrieved"):
                st.dataframe(pd.DataFrame(payload["retrieved"])[
                    ["rank", "company", "page", "item", "rerank_score", "score", "preview"]],
                    hide_index=True, width="stretch")


if "last" in st.session_state:
    st.divider()
    show(st.session_state["last"])
