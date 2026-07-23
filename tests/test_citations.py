from service.documents import pages_to_docs
from service.rag import build_index, retrieve_and_pack


def test_page_flows_into_links_and_context():
    pages = [{"page": 1, "text": "Общие положения договора и реквизиты сторон.", "approx": False},
             {"page": 5, "text": "Ответчик обязан уплатить неустойку в размере пятьсот тысяч рублей.", "approx": False}]
    docs = pages_to_docs(pages, source="dogovor.pdf", chunk_chars=1500)
    store = build_index(docs, chunk_tokens=80, overlap=8)
    context, links = retrieve_and_pack(store, "какая неустойка у ответчика", domain=[],
                                       fresh=False, budget_tokens=300)
    assert links, "expected a citation link"
    top = links[0]
    assert top["page"] == 5 and top["ref_id"] == "dogovor.pdf#p5"    # cites the right page
    assert "стр. 5" in context and "dogovor.pdf" in context           # model sees the citation tag


def test_unpaged_docs_unchanged_no_page_key():
    docs = [{"kind": "note", "ref_id": "N1", "domain_id": "", "title": "Заметка",
             "text": "Просто текст без страниц про нетворкинг."}]
    store = build_index(docs, chunk_tokens=80, overlap=8)
    context, links = retrieve_and_pack(store, "нетворкинг", domain=[], fresh=False, budget_tokens=300)
    assert links and "page" not in links[0]                           # backward compatible
    assert "стр." not in context                                      # no citation tag when unpaged
