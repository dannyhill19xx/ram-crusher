"""One summary pass for a document that fits one prompt — and map-reduce for one that does not.

The prefix cache only pays when consecutive passes see the SAME context. Four passes run over each
document (summary, field extraction, risk flags, review), but the summary got per-page map chunks
while the rest got the full text, so the document was re-prefilled. Measured 2026-08-05 on one
contract through llama-server with GigaChat3.1 IQ3_M:

    базовая                     510 с
    общий префикс               457 с  (-10%)
    общий префикс + один проход 305 с  (-40%)

with 7 verified citations and 7/8 card fields in every case.

The guard that matters here is the OTHER half: above `_EXTRACT_BOUND` nothing may change. Map-reduce
exists so a 300-page contract never becomes one impossible CPU prompt, and an optimisation that
quietly removes that is a much worse bug than the slowness it cures.
"""
import os

import pytest

import integrations.legal.pipeline as pl

SHORT_PAGE = ("1. Предметом договора является поставка товара покупателю согласно спецификации. "
              "2. Стоимость товара составляет 250000 рублей. "
              "3. Срок поставки тридцать дней с момента оплаты. "
              "4. Неустойка составляет 0.1 процента за каждый день просрочки.")


@pytest.fixture(autouse=True)
def _clean_env():
    old = os.environ.pop("LEGAL_SINGLE_PASS_SUMMARY", None)
    yield
    if old is None:
        os.environ.pop("LEGAL_SINGLE_PASS_SUMMARY", None)
    else:
        os.environ["LEGAL_SINGLE_PASS_SUMMARY"] = old


def _pages(n):
    return [{"text": SHORT_PAGE, "page": i + 1} for i in range(n)]


def _counting_model():
    seen = []

    def fn(system, context, question, max_tokens=None):
        seen.append(context)
        yield "{}" if "Верни JSON" in question else "выжимка"
    return fn, seen


def test_off_by_default():
    assert pl._single_pass_summary() is False


def test_a_short_multi_page_document_is_summarised_in_one_pass_when_enabled():
    os.environ["LEGAL_SINGLE_PASS_SUMMARY"] = "1"
    fn, seen = _counting_model()
    pl.analyze_document(_pages(3), fn)
    full = "\n".join([SHORT_PAGE] * 3)
    assert seen[0] == full, "the summary pass did not receive the whole document"
    assert seen.count(full) >= 2, (
        "the summary and the later passes must see the SAME text, or the prefix cache cannot hit")


def test_the_same_document_still_goes_page_by_page_when_disabled():
    fn, seen = _counting_model()
    pl.analyze_document(_pages(3), fn)
    assert seen[0] == SHORT_PAGE, "default behaviour changed"


def test_a_long_document_still_goes_through_map_reduce_even_with_the_flag_on():
    """The guarantee: past the bound, a document is never handed over as one prompt."""
    os.environ["LEGAL_SINGLE_PASS_SUMMARY"] = "1"
    n = (pl._EXTRACT_BOUND // len(SHORT_PAGE)) + 5
    fn, seen = _counting_model()
    pl.analyze_document(_pages(n), fn)
    full = "\n".join([SHORT_PAGE] * n)
    assert len(full) > pl._EXTRACT_BOUND, "the fixture must exceed the bound, or it proves nothing"
    assert seen[0] != full, "a document past the bound was summarised as ONE prompt"
    assert seen[0] == SHORT_PAGE


def test_a_long_document_makes_one_summary_call_per_page():
    os.environ["LEGAL_SINGLE_PASS_SUMMARY"] = "1"
    n = (pl._EXTRACT_BOUND // len(SHORT_PAGE)) + 5
    fn, seen = _counting_model()
    pl.analyze_document(_pages(n), fn)
    assert seen.count(SHORT_PAGE) >= n, (
        f"expected at least {n} per-page summary calls, saw {seen.count(SHORT_PAGE)}")


def test_truncation_reporting_survives_the_single_pass_path():
    os.environ["LEGAL_SINGLE_PASS_SUMMARY"] = "1"

    def long_model(system, context, question, max_tokens=None):
        yield " ".join(f"слово{i}" for i in range(max_tokens or 40))

    res = pl.analyze_document(_pages(2), long_model, count_tokens=lambda t: len(t.split()))
    assert res["summary_truncated"] is True, (
        "a summary that hit its ceiling stopped being reported on the new path")


def test_the_page_number_is_kept_on_the_single_pass_summary():
    os.environ["LEGAL_SINGLE_PASS_SUMMARY"] = "1"
    fn, _ = _counting_model()
    res = pl.analyze_document(_pages(2), fn)
    assert "стр. 1" in res["summary"], "the summary lost its page attribution"
