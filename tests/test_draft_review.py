from service.draft import draft_from_template
from service.review import broken_references, review_document, review_issues


# ---- P2.7 drafting ----
def test_draft_passes_template_and_context_and_returns_text():
    seen = {}
    def fake(system, context, question, max_tokens):
        seen["system"], seen["context"], seen["question"] = system, context, question
        yield "ПРЕТЕНЗИЯ\n1. ... [требует уточнения]"
    out = draft_from_template(fake, template="Шаблон претензии", context="Материалы дела",
                              instructions="сумма 500000")
    assert "ПРЕТЕНЗИЯ" in out
    assert "Шаблон претензии" in seen["question"] and "сумма 500000" in seen["question"]
    assert seen["context"] == "Материалы дела"


# ---- P2.8 deterministic broken references ----
def test_broken_references_detected():
    text = ("1. Общие положения.\n2.1. Оплата.\n"
            "Ответственность по п. 5.2 наступает при просрочке, см. также пункт 2.1.")
    # 5.2 referenced but never defined; 2.1 both referenced and defined
    assert broken_references(text) == ["5.2"]


def test_no_broken_references_when_all_defined():
    text = "5.2. Ответственность.\nСогласно п. 5.2 сторона уплачивает неустойку."
    assert broken_references(text) == []


def test_review_document_combines_layers():
    def fake(system, context, question, max_tokens):
        yield "- Сумма в п.3 (500 000) не совпадает с п.7 (450 000)\n"
    rep = review_document(fake, "Ссылка на п. 9.9.\n1. Предмет.")
    assert rep["broken_references"] == ["9.9"]              # deterministic
    assert rep["issues"] == ["Сумма в п.3 (500 000) не совпадает с п.7 (450 000)"]  # model
