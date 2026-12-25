"""The three routers: prefix (legal), entity (finance) and none (general)."""
import pytest

from local_rag.route import MIN_MARGIN, MIN_SCORE, EntityRouter, NoRouter, Router, make_router, normalize_form, terms, words

DOCS = [dict(doc_id="cuad/acme.txt", title="Acme Robotics Supply Agreement", summary=""),
        dict(doc_id="cuad/zenith.txt", title="Zenith Foods Distribution Agreement", summary=""),
        dict(doc_id="cuad/acme2.txt", title="Acme Logistics License", summary="")]


def filing(doc_id, company, ticker, form, year):
    return dict(doc_id=doc_id, title=f"{company} {form} {year}", summary="",
                meta=dict(company=company, ticker=ticker, form=form, fiscal_year=year))


FILINGS = [filing("sec/aapl-10k-2023", "Apple Inc.", "AAPL", "10-K", "2023"),
           filing("sec/aapl-10k-2022", "Apple Inc.", "AAPL", "10-K", "2022"),
           filing("sec/aapl-10q-2023", "Apple Inc.", "AAPL", "10-Q", "2023"),
           filing("sec/msft-10k-2023", "Microsoft Corporation", "MSFT", "10-K", "2023"),
           filing("sec/ge-10k-2023", "General Electric Company", "GE", "10-K", "2023")]


def test_prefix_thresholds_are_configurable_with_unchanged_defaults():
    assert (MIN_SCORE, MIN_MARGIN) == (.44, .07)
    query = "Consider the Acme Supply Contract; who pays freight?"
    score, doc, margin = Router(DOCS).top(query)
    assert doc == "cuad/acme.txt" and 0 < margin < score <= 1
    assert Router(DOCS).route(query)["doc_id"] == "cuad/acme.txt"
    assert Router(DOCS).route(query)["doc_ids"] == ["cuad/acme.txt"]
    assert Router(DOCS, min_score=score + .01).route(query) is None
    assert Router(DOCS, min_margin=margin + .01).route(query) is None
    assert Router(DOCS).route("Who pays freight?") is None  # no named-document prefix
    assert Router(DOCS).question(query) == "who pays freight?"


def test_prefix_tokens_are_frozen_but_entity_tokens_keep_form_names():
    # The legal router keeps the tokenization of the measured configuration; the finance router keeps "10-k".
    assert {"10", "k"} <= terms("the 10-K filing") and "10-k" not in terms("the 10-K filing")
    assert "10-k" in words("the 10‑K filing") and "the" not in words("the 10-K filing")
    assert [normalize_form(f) for f in ("10k", "10-q/a", "s1", "20 F", "10‑K")] == ["10-K", "10-Q/A", "S-1", "20-F",
                                                                                     "10-K"]


def test_entity_router_finds_company_form_and_year_anywhere():
    router = EntityRouter(FILINGS)
    route = router.route("What was Apple's total net sales in its fiscal 2023 10-K?")
    assert route["doc_ids"] == ["sec/aapl-10k-2023"] and route["score"] > .5
    assert router.route("How did AAPL revenue change?")["doc_ids"] == ["sec/aapl-10k-2023", "sec/aapl-10k-2022",
                                                                       "sec/aapl-10q-2023"]
    assert router.route("Apple FY22 annual report")["doc_ids"] == ["sec/aapl-10k-2022"]
    both = router.route("Compare Microsoft and Apple operating income in 2023 10-K filings")
    assert set(both["doc_ids"]) == {"sec/msft-10k-2023", "sec/aapl-10k-2023"}
    assert router.route("What is a deferred tax asset?") is None
    assert router.route("Which company makes the best apples?") is None  # lowercase word, not the company name
    # A year no filing covers leaves the company's filings unnarrowed rather than empty.
    assert len(router.route("Apple 10-K for 2019")["doc_ids"]) == 2
    assert router.question("Apple 10-K?") == "Apple 10-K?"


def test_entity_router_ignores_documents_without_a_company():
    assert EntityRouter(DOCS).route("Acme 10-K 2023") is None


def test_no_router_and_factory():
    assert NoRouter(DOCS).route("Consider Acme Robotics; who pays?") is None
    assert isinstance(make_router("none", DOCS), NoRouter) and make_router("entity", FILINGS).kind == "entity"
    with pytest.raises(ValueError, match="Unknown router"):
        make_router("embedding", DOCS)
    with pytest.raises(ValueError, match="thresholds"):
        Router(DOCS, min_score=1.5)
