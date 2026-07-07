"""The BM25 tokenizer must work on Russian (client blocker: [A-Za-z0-9]+ -> 0 RU tokens)."""
from ramcrusher.retriever import _words, BM25Retriever
from ramcrusher.store import ContextStore


def test_words_tokenizes_cyrillic():
    toks = _words("Найди эксперта по маркетингу в клубе Атланты")
    assert "эксперта" in toks and "маркетингу" in toks and "атланты" in toks
    # ascii still works and mixed scripts are kept
    assert set(_words("Python и AI 2026")) >= {"python", "ai", "2026"}


def test_russian_stopwords_removed():
    # function words carry no signal; must be dropped so BM25 isn't scored by "и/в/по"
    toks = _words("и в по на что как это")
    assert toks == []


def test_bm25_retrieves_russian_needle():
    store = ContextStore(chunk_tokens=40, overlap=4)
    store.ingest([
        "Клуб проводит встречу по нетворкингу в Москве в четверг.",
        "Эксперт по венчурным инвестициям Иван Петров помогает резидентам с раундами.",
        "Расписание бассейна и спортзала на выходные.",
    ])
    hits = store.retrieve("кто эксперт по инвестициям", k=1)
    assert "инвестициям" in hits[0].text
