"""Tests for indexing several reports. Uses the real PDFs when present, no embedding model."""
import numpy as np
import pytest

from finsight.config import DOCUMENTS, RAW_DIR
from finsight.indexing import build_combined_store, process_document, summary

HAVE_PDFS = all((RAW_DIR / d["pdf"]).exists() for d in DOCUMENTS)


@pytest.fixture(scope="module")
def documents():
    if not HAVE_PDFS:
        pytest.skip("report PDFs not downloaded")
    return [process_document(spec, out_dir=None) for spec in DOCUMENTS]


def test_every_record_carries_its_report_metadata(documents):
    for doc in documents:
        for c in doc["text_chunks"] + doc["table_chunks"]:
            assert c["company"] == doc["spec"]["company"]
            assert c["period_end"] == doc["spec"]["period_end"]


def test_both_reports_have_risk_factor_chunks(documents):
    # The Item 1A filter (Phase 14) must work for NVIDIA's page layout too
    assert all(row["risk_factor_chunks"] > 50 for row in summary(documents))


class FakeModel:
    def encode(self, texts, **kwargs):
        vecs = np.ones((len(texts), 4), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def test_combined_store_has_unique_ids_from_both_reports(documents):
    store = build_combined_store(FakeModel(), model_name="fake", documents=documents)
    companies = {c["company"] for c in store.chunks}
    assert companies == {"Microsoft", "NVIDIA"}
    assert store.index.ntotal == len(store.chunks) == len({c["chunk_id"] for c in store.chunks})
