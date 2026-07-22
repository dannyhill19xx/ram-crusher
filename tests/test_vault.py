from service.vault import read_vault


def _write(tmp_path, rel, content):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def test_reads_title_from_heading_and_body_text(tmp_path):
    _write(tmp_path, "wiki/note1.md", "# Митап по нетворкингу\n\nПодробности встречи.")
    docs = read_vault(tmp_path)
    assert len(docs) == 1
    d = docs[0]
    assert d["title"] == "Митап по нетворкингу"
    assert "Подробности встречи." in d["text"]
    assert d["kind"] == "note"


def test_falls_back_to_filename_when_no_heading(tmp_path):
    _write(tmp_path, "wiki/no_heading.md", "Просто текст без заголовка.")
    docs = read_vault(tmp_path)
    assert docs[0]["title"] == "no_heading"


def test_domain_id_is_top_level_folder(tmp_path):
    _write(tmp_path, "raw/a.md", "# A\ntext a")
    _write(tmp_path, "wiki/b.md", "# B\ntext b")
    docs = {d["ref_id"]: d for d in read_vault(tmp_path)}
    assert docs["raw/a.md"]["domain_id"] == "raw"
    assert docs["wiki/b.md"]["domain_id"] == "wiki"


def test_wikilinks_are_folded_into_text_as_context_and_syntax_stripped(tmp_path):
    _write(tmp_path, "wiki/event.md",
          "# Митап\n\nСпикер из [[Компания Икс|Компании Икс]] расскажет про [[Инвестиции]].")
    d = read_vault(tmp_path)[0]
    assert "Связанные заметки:" in d["text"]
    assert "Компания Икс" in d["text"] and "Инвестиции" in d["text"]
    assert "[[" not in d["text"] and "]]" not in d["text"]
    # the pipe's DISPLAY half is dropped from the body -- the canonical link TARGET
    # is kept instead, so the body text matches the linked note's own title (helps
    # retrieval/stemming find the same term consistently across notes)
    assert "Компании Икс" not in d["text"]


def test_empty_note_after_stripping_is_skipped(tmp_path):
    _write(tmp_path, "wiki/empty.md", "   \n\n  ")
    assert read_vault(tmp_path) == []


def test_nested_and_flat_files_both_read(tmp_path):
    _write(tmp_path, "top.md", "# Top\ntext")
    _write(tmp_path, "a/b/deep.md", "# Deep\ntext")
    docs = {d["title"] for d in read_vault(tmp_path)}
    assert docs == {"Top", "Deep"}


def test_acl_gate_excludes_unpublished_and_private_notes(tmp_path):
    _write(tmp_path, "wiki/public.md", "---\npublished: true\n---\n# Public\nvisible note")
    _write(tmp_path, "wiki/draft.md", "---\npublished: false\n---\n# Draft\nsecret draft note")
    _write(tmp_path, "wiki/personal.md", "---\nprivate: true\n---\n# Personal\npersonal note")
    refs = {d["ref_id"] for d in read_vault(tmp_path)}
    blob = " ".join(d["text"] for d in read_vault(tmp_path))
    assert "wiki/public.md" in refs
    assert "wiki/draft.md" not in refs and "wiki/personal.md" not in refs
    assert "secret draft" not in blob and "personal note" not in blob
