"""Defect 3: the abstain path was dead in the SHIPPED configuration.

`service/rag.search_clauses` drops hits with `score <= 0` and its docstring calls an empty list the
honest answer; ТКП §7 makes the abstain rate a headline pilot criterion. But
`integrations/legal/webapp_entry.py` built the production index with no `dense_abstain_floor`,
while `service/app.py` passes it in all three of its `build_index` calls. Under the shipped
`RAG_HYBRID=1` with the embedder present, RRF gives every chunk in the corpus a positive score, so
`score <= 0` never fires and the appliance answers every query, including nonsense.

Every existing test built a BM25-only index, where the floor is irrelevant — which is why
`tests/test_clause_search.py::test_zero_score_hits_are_dropped_so_the_ui_can_show_nothing` passed
while pinning a property the shipped product did not have. These tests build the HYBRID
configuration and go through the real search screen.
"""
import ast
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from integrations.legal.webapp import LEGAL_ABSTAIN_FLOOR, create_legal_app, resolve_abstain_floor

REPO = Path(__file__).resolve().parents[1]

# A discriminating stand-in embedder: unrelated text gets an ORTHOGONAL vector, so cosine
# similarity is 0 and the magnitude veto has something real to veto. A constant-vector fake would
# score 1.0 for everything and prove nothing.
_TOPICS = [("supply", "поставк товар отгруз оплат неустойк договор покупател"),
           ("football", "футбол чемпионат матч стадион турнир")]
_DIM = len(_TOPICS) + 1


def _embed(text):
    low = (text or "").lower()
    for i, (_, words) in enumerate(_TOPICS):
        if any(w in low for w in words.split()):
            return [1.0 if j == i else 0.0 for j in range(_DIM)]
    return [0.0] * (_DIM - 1) + [1.0]


EMBED_FNS = (_embed, _embed)

DOCS = [{"text": "1. Поставщик обязуется передать Покупателю товар партиями по согласованному "
                 "графику отгрузки. 2. Покупатель оплачивает товар в течение десяти дней.",
         "kind": "supply", "ref_id": "postavka.pdf#p1", "title": "Договор поставки № 17",
         "page": 1}]

NONSENSE = "футбольный чемпионат расписание матчей стадион"
ANSWERABLE = "поставка товара отгрузка оплата"


def _client(floor):
    app = create_legal_app(stream_fn=lambda s, c, q, m: iter(["ok"]),
                           embed_fns=EMBED_FNS, dense_abstain_floor=floor)
    app.state.index.ingest_docs(DOCS)
    return app, TestClient(app)


def test_the_stand_in_embedder_really_discriminates():
    """Guard the fixture: an embedder that returns the same vector for everything would make the
    tests below pass for the wrong reason."""
    same = sum(a * b for a, b in zip(_embed(DOCS[0]["text"]), _embed(ANSWERABLE)))
    other = sum(a * b for a, b in zip(_embed(DOCS[0]["text"]), _embed(NONSENSE)))
    assert same == pytest.approx(1.0) and other == pytest.approx(0.0)


def test_hybrid_without_the_floor_answers_even_a_nonsense_query():
    """The defect, reproduced through the shipped UI: this is what the appliance did."""
    app, c = _client(None)
    assert len(app.state.index) > 0
    hits = c.get("/", params={"q": NONSENSE}).text
    assert "Ничего не найдено" not in hits, "fixture is wrong: hybrid must be scoring everything"
    assert "Договор поставки" in hits


def test_hybrid_with_the_floor_refuses_a_nonsense_query():
    app, c = _client(LEGAL_ABSTAIN_FLOOR)
    assert "Ничего не найдено" in c.get("/", params={"q": NONSENSE}).text


def test_the_floor_does_not_silence_an_answerable_query():
    """An abstain gate that abstains from everything is not a fix."""
    app, c = _client(LEGAL_ABSTAIN_FLOOR)
    assert "Договор поставки" in c.get("/", params={"q": ANSWERABLE}).text


def test_the_appliance_defaults_the_floor_on():
    """ТКП §7 measures the refusal rate; the config's own comment names this appliance as the
    place where a wrong answer costs more than a missing one. An operator can still override or
    disable it through RAG_DENSE_ABSTAIN_FLOOR."""
    assert resolve_abstain_floor(None) == LEGAL_ABSTAIN_FLOOR
    assert resolve_abstain_floor(0.7) == 0.7
    assert resolve_abstain_floor(0.0) == 0.0        # explicit 0 = operator turned it off


def test_the_production_entry_point_builds_its_index_with_the_floor():
    """Pins the actual shipped file: it cannot be imported in a test (it loads a 4.7 GB model at
    import time), so the wiring is asserted on its source."""
    src = (REPO / "integrations" / "legal" / "webapp_entry.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "create_legal_app"]
    assert len(calls) == 1
    kwargs = {kw.arg for kw in calls[0].keywords}
    assert "dense_abstain_floor" in kwargs, "the production app is built without the abstain floor"
    assert "resolve_abstain_floor" in src
