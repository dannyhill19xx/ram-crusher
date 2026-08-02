r"""`_highlight`: it must not corrupt the text it highlights, and it must not cost minutes.

DEFECT 2 (high) — one `_re.sub` per distinct query word PER rendered chunk, and `/legal/doc`
renders every chunk of a document. Measured 2026-08-01 on a 300-chunk (62 KB) document, one GET:

    baseline (no q)   0.01 s
    200 words          0.34 s
    500 words          0.89 s
    512 words          2.36 s    <- the cliff
    520 words          4.17 s
    1000 words        15.61 s
    2000 words        31.94 s
    4000 words        64.57 s    (the reviewer's slower box: 66.7 / 130.6 / 253.6 s)

The cliff sits exactly at Python `re`'s pattern cache size (`re._MAXCACHE == 512`): past it every
`sub()` recompiles its pattern, so the per-word cost jumps ~9x. Uvicorn accepts a 28 KB URL
(measured: HTTP 404 in 2 ms for an 8, 14 and 28 KB query string), the route is unauthenticated in
the default configuration, and the request is trivially parallelised — a hang-the-appliance
primitive. `_re.escape` already protects the pattern and `findall(r"\w{3,}")` over a 96 KB query
costs 3.2 ms: the regex INPUT was never the problem, the multiplication was.

DEFECT 5 (low, in a product that sells verbatim text) — `_highlight` escaped first and then
substituted on the ESCAPED string, so a query token matched inside an HTML entity. Measured:

    text 'Пункт 5 &amp; 6 договора', q='amp'
        -> 'Пункт 5 &<mark>amp</mark>;<mark>amp</mark>; 6 договора'  (renders as '&amp;amp;')
    text 'Стороны "подтверждают" условие', q='quot'
        -> 'Стороны &<mark>quot</mark>;подтверждают&<mark>quot</mark>; условие'
    text "Договор О'Коннора", q='x27'
        -> 'Договор О&#<mark>x27</mark>;Коннора'
    text 'Условие о залоге и слово mark тут', q='mark залог'
        -> 'Условие о <<mark>mark</mark>>залог</<mark>mark</mark>> и слово <mark>mark</mark> тут'

That last one is the worst: `</<` opens an HTML5 **bogus comment**, which silently swallows
document text up to the next `>`. No XSS is constructible (every `<` the function introduces is
followed by `m` or `/`), but silent content loss in a law firm's quotation view is the defect.

The invariant both halves are tested against: stripping the <mark> tags from the output and
unescaping it must give back the ORIGINAL text, character for character.
"""
import html as _html
import re
import time

from fastapi.testclient import TestClient

from integrations.legal.webapp import (_HIGHLIGHT_MAX_TERMS, _highlight, create_legal_app)
from service.rag import build_index

_TAGS = re.compile(r"</?mark>")


def _plain(marked):
    """What the browser actually shows: drop the tags this function inserted, undo the escaping."""
    return _html.unescape(_TAGS.sub("", marked))


# --------------------------------------------------- DEFECT 5: no corruption, no content loss

CASES = [
    ("Пункт 5 &amp; 6 договора", "amp"),
    ('Стороны "подтверждают" условие поставки', "quot"),
    ("Договор О'Коннора и партнёров", "x27"),
    ("Условие о залоге и слово mark тут", "mark залог"),
    ("Условие о залоге и слово mark тут", "mark"),
    ("Залог товаров в обороте на складе", "залог товаров"),
    ("Стоимость <b>250000</b> рублей & НДС", "стоимость"),
    ("Пункт 5 &amp; 6 договора", "amp quot x27 mark"),
]


def test_no_query_ever_loses_or_alters_a_character_of_the_document():
    for text, q in CASES:
        out = _highlight(text, q)
        assert _plain(out) == text, (
            f"q={q!r} corrupted the text\n  in:  {text!r}\n  out: {out!r}\n"
            f"  seen by the reader: {_plain(out)!r}")


def test_the_output_never_contains_a_bogus_comment_opener():
    """`</<` starts an HTML5 bogus comment and swallows everything up to the next '>'."""
    for text, q in CASES:
        out = _highlight(text, q)
        assert "</<" not in out, f"q={q!r} produced a bogus-comment opener: {out!r}"


def test_a_query_word_inside_an_html_entity_is_not_highlighted():
    """'amp', 'quot' and 'x27' only ever appear because WE escaped the text; they are not words
    of the document and must not be marked."""
    assert "<mark>" not in _highlight("Пункт 5 & 6 договора", "amp")
    assert "<mark>" not in _highlight('Стороны "подтверждают" условие', "quot")
    assert "<mark>" not in _highlight("Договор О'Коннора", "x27")


def test_document_markup_is_still_escaped_not_executed():
    """The reason the function escaped first in the first place. Untrusted contract text must not
    become live HTML in a law firm's browser -- and the fix must not trade one defect for that."""
    out = _highlight("1. Условие <script>alert(1)</script> о залоге.", "залоге")
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert "<mark>залоге</mark>" in out


def test_a_normal_russian_query_still_highlights_every_occurrence():
    out = _highlight("Залог товаров в обороте; предмет залога описан в приложении.", "залог")
    assert out.count("<mark>") == 2
    assert "<mark>Залог</mark>" in out and "<mark>залог</mark>" in out


def test_the_longest_matching_term_wins_at_a_given_position():
    """One combined alternation must not let a short term eat the start of a longer one."""
    out = _highlight("Залогодатель передает товар", "залог залогодатель")
    assert "<mark>Залогодатель</mark>" in out


def test_an_empty_or_wordless_query_marks_nothing_and_changes_nothing():
    for q in ("", None, "   ", "?! -- 5 6"):
        out = _highlight("Пункт 5 & 6 договора", q)
        assert "<mark>" not in out
        assert _plain(out) == "Пункт 5 & 6 договора"


# ------------------------------------------------- DEFECT 2: bounded cost, whatever the URL says

CLAUSE = ("{i}. Поставщик обязуется передать Покупателю товар в количестве согласно "
          "спецификации, а Покупатель обязуется принять и оплатить товар в течение "
          "тридцати банковских дней с момента поставки партии номер {i}.")
BIG_DOC = [{"text": CLAUSE.format(i=i), "kind": "supply", "ref_id": f"big.txt#p1.{i}",
            "title": "Договор поставки № 1", "page": 1} for i in range(1, 301)]

# TWO DIFFERENT GUARDS, because the two routes have different confounds. Getting this wrong once
# already produced a flaky test (see the search-screen note below), so the distinction is spelled
# out rather than assumed.
#
# DOCUMENT VIEW -- a ratio works. `/legal/doc` does no retrieval: the same 300 chunks are rendered
# whatever the query says, so the ONLY thing a longer query changes is highlighting. A baseline
# taken on the same machine in the same run is therefore a fair control, and it is machine-
# independent, which an absolute second-count is not. It fails hard on the defect it exists for:
# the per-word multiplication cost 15.6 s at 1000 words and 64.6 s at 4000 against a ~6 ms
# baseline -- ratios in the thousands.
RENDER_RATIO = 8.0
RENDER_FLOOR = 0.5      # s; a render this quick is fine regardless of what the baseline was

# SEARCH SCREEN -- NO timing guard at all, deliberately. `/?q=` renders 10 hits rather than 300
# chunks, so highlighting is a small share of a request dominated by BM25 over the query's terms.
# Measured 2026-08-02 on the dev box, 2000 junk words: capped 0.516 s, cap removed 0.717 s. A 0.2 s
# signal under 0.5 s of legitimate retrieval cost cannot be separated by any threshold, and two
# attempts proved it -- a ratio guard flaked on 2 of 4 runs, and a 3.0 s absolute budget still
# PASSED with the cap removed. Both read as coverage while detecting nothing. The route is now
# guarded functionally instead (see test_the_search_screen_applies_the_same_cap).



def _bounded(secs, base, what):
    limit = max(RENDER_FLOOR, base * RENDER_RATIO)
    assert secs <= limit, (
        f"{what} took {secs:.2f} s against a {base:.3f} s baseline on this machine "
        f"(limit {limit:.2f} s = max({RENDER_FLOOR}, {RENDER_RATIO}x baseline)); "
        f"the per-word multiplication is back")


def _junk(n):
    return " ".join(f"слово{i:05d}" for i in range(n))


def _doc_route(app):
    return next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/legal/doc")


def _render(document, q):
    t = time.perf_counter()
    out = document(src="big.txt", q=q)
    return out, time.perf_counter() - t


def test_a_pathological_query_cannot_burn_the_cpu_of_the_whole_appliance():
    """The 300-chunk document rendered with the query sizes that were measured at 15.6 s, 31.9 s
    and 64.6 s. Called through the route function directly because httpx refuses to BUILD a
    query string this long -- uvicorn does not (measured: 28 KB URL accepted)."""
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(BIG_DOC))
    TestClient(app).get("/health")                 # start the app so app.state is live
    document = _doc_route(app)

    _render(document, "")                          # warm caches so the baseline is not first-call
    _, base = _render(document, "")
    for n in (512, 1000, 2000, 4000):
        _, secs = _render(document, "товар поставщик " + _junk(n))
        _bounded(secs, base, f"{n} distinct query words rendering one document")


def test_the_highlighting_cap_is_disclosed_rather_than_silently_applied():
    """Capping is the honest fix, but a lawyer who searched 200 terms and sees 64 marked must be
    told, or the page quietly lies about what it found."""
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(BIG_DOC))
    TestClient(app).get("/health")
    document = _doc_route(app)

    # Absolute numbers on purpose — see the note in test_the_search_screen_applies_the_same_cap.
    # Sizing this query as `_HIGHLIGHT_MAX_TERMS + 40` made the expectation move with the constant:
    # raising the cap to 100000 also grew the query to 100040, the cap still "applied", and the
    # test stayed green with the protection effectively gone. Verified by doing it.
    n = 2000
    over = document(src="big.txt", q=_junk(n))
    m = re.search(r"Выделено слов запроса:\s*(\d+)\s*из\s*(\d+)", over)
    assert m, "the page does not say how many of the query's words were actually highlighted"
    shown, total = int(m.group(1)), int(m.group(2))
    assert total >= n and shown < 200, (
        f"disclosed {shown} of {total} highlighted for a {n}-word query; the cap is not bounding "
        f"the per-chunk work this test exists to bound")

    under = document(src="big.txt", q="товар поставщик оплата")
    assert "подсвеч" not in under.lower(), (
        "a query well under the cap must not be told about a cap that did not apply")


def test_the_cap_keeps_the_terms_the_lawyer_typed_first():
    """The real terms lead a query; the padding that makes the attack trails it."""
    marked = _highlight("Поставщик передает товар покупателю",
                        "поставщик товар " + _junk(_HIGHLIGHT_MAX_TERMS * 4))
    assert "<mark>Поставщик</mark>" in marked and "<mark>товар</mark>" in marked


def test_the_search_screen_applies_the_same_cap():
    """`/?q=` must cap highlighting exactly as `/legal/doc` does.

    Asserted FUNCTIONALLY, not with a stopwatch, and the reason is worth recording. This test used
    to time the route, which cannot work here: `/?q=` renders 10 hits, not 300 chunks, so the
    highlight cost is small next to BM25 over the query's terms. Measured 2026-08-02 on the dev
    box with 2000 junk words -- capped 0.516 s, cap removed 0.717 s. The signal is 0.2 s buried in
    0.5 s of legitimate retrieval, so no threshold separates them: the version before this one
    flaked on 2 of 4 runs AND still passed with the cap removed. A timing guard that cannot fail
    on the defect it names is worse than none, because it reads as coverage.

    The document-view test above is where timing does work (no retrieval, 300 chunks, 1.77 s vs a
    0.02 s baseline when the cap is gone). Here the checkable property is that the cap applies and
    is disclosed -- deterministic and machine-independent.
    """
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(BIG_DOC))
    TestClient(app).get("/health")
    home = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/")

    # ABSOLUTE numbers, not `_HIGHLIGHT_MAX_TERMS`. Deriving the expectation from the constant
    # under test makes the test track the implementation: raising the cap to 100000 raised the
    # expectation with it and the test stayed green while the defect was fully restored. Verified
    # by doing exactly that. 2000 is far past any defensible cap, so a disclosure MUST appear.
    n = 2000
    over = home(q="товар поставка " + _junk(n), kind=[])
    m = re.search(r"Выделено слов запроса:\s*(\d+)\s*из\s*(\d+)", over)
    assert m, (
        f"a {n}-word query produced no highlight-cap disclosure: `/?q=` is marking every term the "
        f"URL contains, so the per-word multiplication is reachable here even though "
        f"`/legal/doc` is protected")
    shown, total = int(m.group(1)), int(m.group(2))
    assert total >= n, f"the page under-reports the query it received ({total} < {n})"
    assert shown < 200, (
        f"the search screen highlighted {shown} distinct terms of {total}; the cap is not "
        f"meaningfully bounding the work")

    under = home(q="товар поставка", kind=[])
    assert "подсвеч" not in under.lower(), (
        "a query well under the cap must not be told about a cap that did not apply")
