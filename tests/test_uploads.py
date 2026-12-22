"""Tests for uploading a 10-K (Phase 24d). A fake embedding model stands in for bge-small: no downloads, no API."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_quality import filler, known_layout_10k, make_pdf  # noqa: E402

from finsight.query_rewriting import RewritingRetriever, no_rewrite  # noqa: E402
from finsight.rag_pipeline import RAGPipeline  # noqa: E402
from finsight.retriever import Retriever  # noqa: E402
from finsight.uploads import (  # noqa: E402
    build_upload_store, check_upload, iso_date, relabel_chunks, suggest_ticker, upload_pipeline, upload_spec,
    validate_upload,
)
from finsight.vector_store import VectorStore  # noqa: E402


class FakeModel:
    """Deterministic 16-dimensional 'embeddings' from a hash of each word: similar texts share words."""
    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True, **kwargs):
        single = isinstance(texts, str)
        rows = []
        for text in [texts] if single else texts:
            v = np.zeros(16, dtype=np.float32)
            for word in text.lower().split():
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 16] += 1
            rows.append(v / (np.linalg.norm(v) or 1))
        return rows[0] if single else np.array(rows)


@pytest.fixture(scope="module")
def acme_pdf_bytes(tmp_path_factory):
    return make_pdf(tmp_path_factory.mktemp("pdf") / "acme.pdf", known_layout_10k()).read_bytes()


def test_validate_upload():
    assert validate_upload(b"") == "The file is empty."
    assert "doesn't look like a PDF" in validate_upload(b"hello world")
    assert "limit is 1 MB" in validate_upload(b"%PDF" + b"x" * 2_000_000, max_mb=1)
    assert validate_upload(b"%PDF-1.7 ...") is None


def test_check_upload_runs_the_gate_and_reads_the_cover(acme_pdf_bytes):
    report = check_upload(acme_pdf_bytes)
    assert report.status in {"pass", "warn"}                       # no tables in the generated PDF -> warn
    assert report.metadata["company"] == "ACME Widgets" and report.metadata["fiscal_year"] == 2026
    assert report.text_chunks


def test_check_upload_page_limit(acme_pdf_bytes):
    report = check_upload(acme_pdf_bytes, max_pages=10)
    assert report.status == "fail" and "limit 10" in report.checks[0].detail


def test_suggest_ticker_and_iso_date():
    assert suggest_ticker("Apple") == "APPLE" and suggest_ticker("Coca-Cola") == "COCACO"
    assert suggest_ticker(None) == "DOC"
    assert iso_date("September 27, 2026") == "2026-09-27" and iso_date("Sept. 27, 2026") is None
    assert iso_date(None) is None


def test_upload_spec_validates_input():
    spec = upload_spec(" Acme Widgets ", "acme", 2026, "December 31, 2026")
    assert spec == {"pdf": "ACME_FY2026_10K.pdf", "company": "Acme Widgets", "fiscal_year": 2026,
                    "doc_type": "10-K", "period_end": "2026-12-31", "aliases": ["ACME"]}
    with pytest.raises(ValueError, match="2-6 letters"):
        upload_spec("Acme", "A1", 2026, None)
    with pytest.raises(ValueError, match="already built in"):
        upload_spec("microsoft", "MSFT", 2026, None)
    with pytest.raises(ValueError, match="company name"):
        upload_spec("  ", "ACME", 2026, None)


def test_relabel_chunks_sets_citation_fields():
    chunks = [{"document": "UPLOAD_FY0_10K.pdf", "company": "Unknown", "fiscal_year": 0, "page": 3,
               "chunk_id": "UPLOAD_FY0_10K_p003_c00", "text": "x"}]
    out = relabel_chunks(chunks, upload_spec("Acme", "ACME", 2026, "December 31, 2026"))[0]
    assert out["document"] == "ACME_FY2026_10K.pdf" and out["chunk_id"] == "ACME_FY2026_10K_p003_c00"
    assert out["company"] == "Acme" and out["fiscal_year"] == 2026 and out["period_end"] == "2026-12-31"
    assert chunks[0]["company"] == "Unknown"                         # the gate's copy is unchanged


@pytest.fixture(scope="module")
def upload(acme_pdf_bytes):
    report = check_upload(acme_pdf_bytes)
    spec = upload_spec("Acme Widgets", "ACME", 2026, "December 31, 2026")
    calls = []
    store = build_upload_store(report, spec, FakeModel(), progress=lambda done, total: calls.append((done, total)),
                               batch_size=16)
    return report, spec, store, calls


def test_build_upload_store_embeds_every_chunk_with_progress(upload):
    report, spec, store, calls = upload
    assert store.index.ntotal == len(report.text_chunks) == len(store.chunks)
    assert calls[-1] == (len(store.chunks), len(store.chunks)) and len(calls) == -(-len(store.chunks) // 16)
    assert all(c["company"] == "Acme Widgets" and c["document"] == "ACME_FY2026_10K.pdf" for c in store.chunks)


def test_upload_pipeline_searches_only_the_upload_and_shares_models(upload):
    _, spec, store, _ = upload
    model = FakeModel()
    main_chunks = [{"chunk_id": "MSFT_FY2026_10K_p001_c00", "document": "MSFT_FY2026_10K.pdf",
                    "company": "Microsoft", "fiscal_year": 2026, "page": 1, "item": "Item 7",
                    "text": "Revenue increased driven by growth in cloud services."}]
    main_store = VectorStore.build(model.encode([c["text"] for c in main_chunks]), main_chunks, "fake")
    base = RAGPipeline(RewritingRetriever(Retriever(model, main_store, mode="hybrid"), no_rewrite),
                       client="shared-client", min_score=0.0)
    rag = upload_pipeline(base, store, spec)

    retrieved = rag.retrieve_only("Why did revenue increase?")["retrieved"]
    assert retrieved and {r["company"] for r in retrieved} == {"Acme Widgets"}
    assert rag.client == "shared-client" and rag.retriever.retriever.model is model
    assert base.retriever.retriever.store is main_store                 # the main pipeline is untouched

    # A question about a built-in company is refused before retrieval (no LLM call)
    assert rag.retrieve_only("What was Microsoft's revenue?")["unknown_company"] is True
    # ...but the main pipeline still answers Microsoft questions
    assert base.retrieve_only("What was Microsoft's revenue?")["unknown_company"] is False
