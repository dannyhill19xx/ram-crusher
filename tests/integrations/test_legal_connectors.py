import sqlite3

from integrations.legal.connectors import FolderConnector, SqlConnector, load_docs


def test_folder_connector_ingests_files(tmp_path):
    (tmp_path / "a.txt").write_text("Договор поставки один.", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("Договор аренды два.", encoding="utf-8")
    docs = load_docs(FolderConnector(str(tmp_path), domain="legal"))
    sources = {d["source"] for d in docs}
    assert sources == {"a.txt", "b.txt"} and all(d["domain_id"] == "legal" for d in docs)


def test_sql_connector_maps_rows_and_acl_drops(tmp_path):
    db = str(tmp_path / "dms.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE docs(id INTEGER, title TEXT, body TEXT, is_public INTEGER)")
    conn.executemany("INSERT INTO docs VALUES(?,?,?,?)",
                     [(1, "Договор №1", "текст один", 1), (2, "Черновик", "секрет", 0)])
    conn.commit(); conn.close()

    def to_doc(row):
        if not row["is_public"]:                       # ACL gate: private rows dropped
            return None
        return {"kind": "doc", "ref_id": f"dms:{row['id']}", "domain_id": "",
                "title": row["title"], "text": row["body"]}

    docs = load_docs(SqlConnector(db, "SELECT id,title,body,is_public FROM docs", to_doc, driver="sqlite"))
    assert len(docs) == 1                              # private row excluded
    assert docs[0]["ref_id"] == "dms:1" and docs[0]["title"] == "Договор №1"
    assert "секрет" not in " ".join(d["text"] for d in docs)
