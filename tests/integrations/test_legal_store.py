from integrations.legal.store import LegalStore


def test_add_document_and_list(tmp_path):
    s = LegalStore(str(tmp_path / "legal.db"))
    a = s.add_document("dogovor.pdf", pages=3)
    b = s.add_document("dopsogl.docx", pages=1)
    docs = s.list_documents()
    assert [d["id"] for d in docs] == [b, a]                 # newest first
    assert docs[1]["source"] == "dogovor.pdf" and docs[1]["pages"] == 3
    assert all(d["analyzed"] == 0 for d in docs)             # not analyzed yet


def test_save_and_get_analysis_roundtrip_unicode(tmp_path):
    s = LegalStore(str(tmp_path / "legal.db"))
    doc = s.add_document("c.pdf", pages=2)
    result = {"card": {"тип_договора": "поставка"}, "risks": {"flags": ["риск"],
              "missing_protections": ["форс-мажор"]}, "summary": "выжимка"}
    s.save_analysis(doc, result)
    got = s.get_analysis(doc)
    assert got["card"]["тип_договора"] == "поставка" and got["risks"]["flags"] == ["риск"]
    assert s.get_analysis(9999) is None                      # unknown -> None
    assert s.list_documents()[0]["analyzed"] == 1            # now flagged analyzed


def test_save_analysis_is_idempotent_replace(tmp_path):
    s = LegalStore(str(tmp_path / "legal.db"))
    doc = s.add_document("c.pdf")
    s.save_analysis(doc, {"summary": "v1"})
    s.save_analysis(doc, {"summary": "v2"})                  # re-analyze replaces
    assert s.get_analysis(doc)["summary"] == "v2"


def test_audit_log(tmp_path):
    s = LegalStore(str(tmp_path / "legal.db"))
    s.log("upload", "dogovor.pdf")
    s.log("analyze", "doc 1")
    a = s.audit()
    assert [e["action"] for e in a] == ["analyze", "upload"]  # newest first
    assert a[0]["detail"] == "doc 1"
