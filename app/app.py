"""FinSight RAG: ask questions about Microsoft's and NVIDIA's FY2026 10-K reports, or upload your own.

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
from finsight.uploads import (  # noqa: E402
    MAX_UPLOAD_MB, MAX_UPLOAD_PAGES, UPLOADS_PER_SESSION, build_upload_store, check_upload, new_upload_counter,
    suggest_ticker, upload_pipeline, upload_spec, validate_upload,
)

SAMPLES_PATH = Path(__file__).parent / "sample_answers.json"
logger = logging.getLogger("finsight.app")

st.set_page_config(page_title="FinSight RAG", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Loading the reports and models (first start takes a minute)...")
def get_pipeline():
    return build_pipeline()


@st.cache_resource
def get_daily_counter():
    return DailyCounter()          # shared by every visitor of this server


@st.cache_resource
def get_upload_counter():
    return new_upload_counter()    # uploads per day, shared by every visitor


@st.cache_data
def get_samples():
    return load_samples(SAMPLES_PATH)


# --- uploading a report (Phase 24d) ---------------------------------------------
def upload_label(upload: dict) -> str:
    return f"Your report: {upload['spec']['company']}"


def upload_section() -> None:
    """Upload a 10-K, run the quality gate, confirm the details, index it for this session only."""
    upload = st.session_state.get("upload")
    if upload:
        spec = upload["spec"]
        st.success(f"**{spec['company']}** FY{spec['fiscal_year']} 10-K is ready "
                   f"({upload['chunks']} chunks). Choose it under *Ask about*.")
        st.caption("Kept in this session's memory only: never saved, never shared, gone when you leave.")
        if st.button("Remove uploaded report"):
            for key in ("upload", "upload_check"):
                st.session_state.pop(key, None)
            st.session_state["ask_about_next"] = list(COMPANY_CHOICES)[0]
            st.rerun()
        return

    with st.expander("Upload your own 10-K (PDF)"):
        st.caption(f"Text-based PDFs up to {MAX_UPLOAD_MB:g} MB and {MAX_UPLOAD_PAGES} pages. The report is "
                   "checked first, then indexed in this session's memory only: it is never saved or shared.")
        file = st.file_uploader("10-K PDF", type=["pdf"], label_visibility="collapsed")
        if file is None:
            return
        check = st.session_state.get("upload_check")
        if not check or check["file_id"] != file.file_id:
            error = validate_upload(file.getvalue())
            if error:
                st.error(error)
                return
            if st.session_state.get("uploads_used", 0) >= UPLOADS_PER_SESSION:
                st.warning(f"This demo allows {UPLOADS_PER_SESSION} uploads per session.")
                return
            if not get_upload_counter().try_consume():
                st.warning("The demo's daily upload limit has been reached. Please try again tomorrow.")
                return
            st.session_state["uploads_used"] = st.session_state.get("uploads_used", 0) + 1
            with st.spinner("Checking the report (extracting text and tables)..."):
                try:
                    report = check_upload(file.getvalue())
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Quality check failed for an upload")
                    st.error(f"The PDF couldn't be read ({type(exc).__name__}).")
                    return
            check = {"file_id": file.file_id, "report": report}
            st.session_state["upload_check"] = check
        report = check["report"]

        badge = {"pass": st.success, "warn": st.warning, "fail": st.error}[report.status]
        badge(f"Quality check: **{report.status.upper()}** · {report.stats.get('pages', '?')} pages, "
              f"{len(report.text_chunks)} text chunks, {len(report.table_chunks)} table chunks")
        for item in report.problems():
            st.caption(f"{'❌' if item.status == 'fail' else '⚠️'} **{item.name}**: {item.detail}")
        if report.status == "fail":
            st.caption("This report can't be indexed. Try a text-based (not scanned) 10-K PDF.")
            return

        meta = report.metadata
        with st.form("upload_details"):
            st.caption("Check the details read from the cover page:")
            company = st.text_input("Company", value=meta.get("company") or "")
            ticker = st.text_input("Ticker (used in citations)", value=suggest_ticker(meta.get("company")),
                                   help="2-6 letters, e.g. AAPL. Citations will look like [AAPL FY2026, p. 12].")
            fiscal_year = st.number_input("Fiscal year", min_value=1990, max_value=2100,
                                          value=meta.get("fiscal_year") or 2026, step=1)
            fiscal_year_end = st.text_input("Fiscal year ended", value=meta.get("fiscal_year_end") or "")
            accepted = report.status == "pass" or st.checkbox("Index anyway, with the warnings above")
            go = st.form_submit_button("Index this report", type="primary")
        if not go:
            return
        if not accepted:
            st.warning("Tick 'Index anyway' to continue with the warnings.")
            return
        try:
            spec = upload_spec(company, ticker, int(fiscal_year), fiscal_year_end or None)
        except ValueError as exc:
            st.error(str(exc))
            return
        try:
            base = get_pipeline()
            bar = st.progress(0.0, text="Embedding the report...")
            store = build_upload_store(report, spec, base.retriever.retriever.model,
                                       progress=lambda done, total: bar.progress(
                                           done / total, text=f"Embedding chunks: {done} / {total}"))
            rag = upload_pipeline(base, store, spec)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Indexing an upload failed")
            st.error(f"Indexing failed ({type(exc).__name__}).")
            return
        upload = {"spec": spec, "rag": rag, "chunks": store.index.ntotal, "status": report.status}
        st.session_state["upload"] = upload
        st.session_state.pop("upload_check", None)
        st.session_state["ask_about_next"] = upload_label(upload)   # applied before the radio is drawn
        st.rerun()


# --- sidebar -----------------------------------------------------------------
with st.sidebar:
    st.header("Reports")
    st.dataframe(pd.DataFrame(documents_table()), hide_index=True, width="stretch")
    st.caption("The two fiscal years end on different dates; comparisons state each one.")
    choices = list(COMPANY_CHOICES)
    if st.session_state.get("upload"):
        choices.append(upload_label(st.session_state["upload"]))
    if "ask_about_next" in st.session_state:                     # a choice made by the upload section
        st.session_state["ask_about"] = st.session_state.pop("ask_about_next")
    if st.session_state.get("ask_about") not in choices:
        st.session_state["ask_about"] = choices[0]
    company_label = st.radio("Ask about", choices, key="ask_about",
                             help="'Both companies' lets the question decide; comparisons search each report "
                                  "separately. An uploaded report is searched on its own.")
    show_details = st.toggle("Show retrieval details", value=False)
    upload_section()
    st.divider()
    st.caption(f"Reranker: {RERANKER_MODEL or 'off'} · Answers by Claude Haiku 5.5, only from the reports.")
    questions_used = st.session_state.get("questions_used", 0)
    st.caption(f"Questions this session: {questions_used} / {SESSION_LIMIT}")

# --- header and input ---------------------------------------------------------
st.title("FinSight RAG")
st.write("Ask about Microsoft's and NVIDIA's fiscal 2026 annual reports (Form 10-K), or upload your own "
         "10-K in the sidebar. Every answer comes only from the reports, with the report and page for each "
         "fact. If the reports don't contain the answer, FinSight says so instead of guessing.")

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
    uploaded = st.session_state.get("upload")
    if uploaded and company_label == upload_label(uploaded):
        st.session_state["pending"] = {"question": question, "company": None, "live": True, "target": "upload"}
    else:
        st.session_state["pending"] = {"question": question, "company": COMPANY_CHOICES[company_label],
                                       "live": True}


# --- answering ------------------------------------------------------------------
def run_live(question: str, company: str | None, target: str | None = None) -> dict | None:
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
            if target == "upload":
                if not st.session_state.get("upload"):
                    st.warning("The uploaded report is no longer available. Please upload it again.")
                    return None
                rag = st.session_state["upload"]["rag"]
            else:
                rag = get_pipeline()
            result, rewrite, seconds = ask(rag, question, company)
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
        payload = run_live(pending["question"], pending.get("company"), pending.get("target"))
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
