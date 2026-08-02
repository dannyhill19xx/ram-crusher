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

# The property under test is BOUNDEDNESS, not speed: a render with 4000 junk query words must
# cost about what a render with two costs. An absolute second-count measures the RUNNER, not the
# code. Measured 2026-08-02 on the dev box, the search-screen case took 0.70 s against the old
# 2.0 s budget -- 2.9x headroom, which a two-core CI runner would eat, turning a real guard into
# a flaky one. So the guard is a RATIO against a baseline taken on the same machine in the same
# run, with an absolute floor below which timer noise and warm-up dominate.
#
# It still fails hard on the defect it exists for: the per-word multiplication cost 15.6 s at
# 1000 words and 64.6 s at 4000 against a ~6 ms baseline -- ratios in the thousands.
RENDER_RATIO = 8.0
RENDER_FLOOR = 0.5      # s; a render this quick is fine regardless of what the baseline was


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

    over = document(src="big.txt", q=_junk(_HIGHLIGHT_MAX_TERMS + 40))
    assert str(_HIGHLIGHT_MAX_TERMS) in over and str(_HIGHLIGHT_MAX_TERMS + 40) in over, (
        "the page does not say how many of the query's words were actually highlighted")

    under = document(src="big.txt", q="товар поставщик оплата")
    assert "подсвеч" not in under.lower(), (
        "a query well under the cap must not be told about a cap that did not apply")


def test_the_cap_keeps_the_terms_the_lawyer_typed_first():
    """The real terms lead a query; the padding that makes the attack trails it."""
    marked = _highlight("Поставщик передает товар покупателю",
                        "поставщик товар " + _junk(_HIGHLIGHT_MAX_TERMS * 4))
    assert "<mark>Поставщик</mark>" in marked and "<mark>товар</mark>" in marked


def test_the_search_screen_is_bounded_too():
    """/?q= renders 10 hits rather than 300 chunks, but it is the same multiplication."""
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]), index=build_index(BIG_DOC))
    TestClient(app).get("/health")
    home = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/")

    def _timed(q):
        t = time.perf_counter()
        home(q=q, kind=[])
        return time.perf_counter() - t

    _timed("товар поставка")                       # warm: first call pays index/tokeniser setup
    base = _timed("товар поставка")
    secs = _timed("товар поставка " + _junk(2000))
    _bounded(secs, base, "/?q= with 2 real terms and 2000 junk words")
