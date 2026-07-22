from ramcrusher.retriever import make_stemmer


def test_default_profile_is_ru_plus_en_backward_compatible():
    stem = make_stemmer()
    assert stem("running") == "run"                       # Latin -> english (unchanged default)
    # Russian inflected forms collapse to one stem (the whole point for BM25 recall)
    assert stem("инвестициям") == stem("инвестиции")


def test_latin_lang_switches_non_cyrillic_stemmer():
    en = make_stemmer()                                   # default english for Latin
    de = make_stemmer("german")                           # german for Latin
    # a German word stems differently under the two profiles -> latin_lang is really applied
    assert de("laufen") != en("laufen")
    # Cyrillic is still Russian regardless of latin_lang
    assert de("инвестициям") == en("инвестициям")


def test_unknown_language_falls_back_to_english_no_crash():
    stem = make_stemmer("klingon")
    assert stem("running") == "run"                       # safe fallback, no exception
