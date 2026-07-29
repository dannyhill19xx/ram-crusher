import io

from docx import Document

from integrations.legal.docx_export import build_docx


def test_build_docx_is_valid_and_faithful():
    result = {"source": "c.pdf", "pages": 2,
              "card": {"тип_договора": "поставка", "обеспечение": ["поручительство ООО Гарант"]},
              "risks": {"flags": ["Односторонний штраф"], "missing_protections": ["форс-мажор", "применимое право"]},
              "review": {"broken_references": ["7.3"], "issues": ["нестыковка", "нестыковка"]},
              "summary": "Ключевые моменты."}
    data = build_docx(result)
    assert data[:2] == b"PK"                                   # .docx is a zip container
    text = "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    assert "поставка" in text and "поручительство ООО Гарант" in text
    assert "форс-мажор" in text and "п. 7.3" in text and "Ключевые моменты." in text
    assert text.count("нестыковка") == 1                       # issues de-duplicated
