"""The formats a legal archive is actually made of, exercised as real files.

`SUPPORTED = (".pdf", ".docx", ".txt", ".md")` and the commercial proposal repeats it, but before
2026-08-02 no test built a real PDF or DOCX and put it through `extract`. The `.pdf`/`.docx`
strings scattered through the suite are invented `ref_id`s in hand-built index fixtures, not
files -- so the two headline formats of the product were covered only by their own claim. Every
demo document was also .txt, which is how the gap stayed invisible.

The scanned-PDF case is the one that matters most in the field: a real archive is full of pages
that are images, with no text layer and no OCR in this stack. The appliance must extract nothing
AND say so by name, because "0 documents indexed" reported as success is how an archive silently
fails to arrive.
"""
import pytest

from service.documents import extract
from service.structure import clause_numbers_in

pytest.importorskip("docx", reason="python-docx is a documented ingestion dependency")
pytest.importorskip("pypdf", reason="pypdf is a documented ingestion dependency")
matplotlib = pytest.importorskip("matplotlib", reason="used only to synthesise a PDF fixture")

TITLE = "ДОГОВОР ОКАЗАНИЯ УСЛУГ № 77-У"
CLAUSES = [
    "1. Предметом договора является оказание консультационных услуг по юридическому "
    "сопровождению хозяйственной деятельности Заказчика.",
    "2. Стоимость услуг составляет 3600000 рублей за календарный год.",
    "3. Оплата производится ежемесячно равными платежами не позднее десятого числа.",
    "4. Исполнитель обязуется соблюдать режим коммерческой тайны.",
    "5. Срок действия договора составляет двенадцать месяцев с момента подписания.",
]


def _docx(path):
    from docx import Document
    d = Document()
    d.add_heading(TITLE, level=0)
    for c in CLAUSES:
        d.add_paragraph(c)
    d.save(str(path))
    return path


def _pdf(path, with_text=True):
    """`with_text=False` renders the page as an IMAGE only — a scan with no OCR."""
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42          # embedded TrueType -> extractable text
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.27, 11.69))
    y = 0.95
    fig.text(0.08, y, TITLE, fontsize=13)
    for c in CLAUSES:
        y -= 0.04
        fig.text(0.08, y, c[:95], fontsize=9)
    if with_text:
        fig.savefig(str(path), format="pdf")
        plt.close(fig)
        return path

    png = path.with_suffix(".png")
    fig.savefig(str(png), format="png", dpi=90)
    plt.close(fig)
    img = plt.imread(str(png))
    fig2 = plt.figure(figsize=(8.27, 11.69))
    ax = fig2.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")
    fig2.savefig(str(path), format="pdf")
    plt.close(fig2)
    png.unlink()
    return path


def test_a_real_docx_contract_yields_its_text_and_clause_numbers(tmp_path):
    pages = extract(str(_docx(tmp_path / "contract.docx")))
    text = "\n".join(p["text"] for p in pages)
    assert TITLE in text
    assert "коммерческой тайны" in text
    assert clause_numbers_in(text)[:5] == ["1", "2", "3", "4", "5"], (
        "clause numbering survives DOCX extraction — the citation depends on it")


def test_a_real_pdf_contract_yields_its_text_and_clause_numbers(tmp_path):
    pages = extract(str(_pdf(tmp_path / "contract.pdf")))
    assert pages, "a PDF with a text layer produced no pages"
    text = "\n".join(p["text"] for p in pages)
    assert "консультационных услуг" in text
    assert clause_numbers_in(text)[:3] == ["1", "2", "3"]


def test_pdf_pages_are_numbered_from_one_because_citations_show_them(tmp_path):
    pages = extract(str(_pdf(tmp_path / "contract.pdf")))
    assert pages[0]["page"] == 1
    assert pages[0]["approx"] is False, (
        "a real PDF page number is exact, not approximated; the citation says 'стр. N'")


def test_a_scanned_pdf_extracts_nothing_rather_than_garbage(tmp_path):
    """No OCR in this stack. Returning nothing is correct; returning noise would be worse, because
    it would enter the index and be quoted as a contract term."""
    assert extract(str(_pdf(tmp_path / "scan.pdf", with_text=False))) == []


def test_the_bulk_seed_names_a_scanned_file_instead_of_counting_it(tmp_path):
    """'0 documents indexed' reported as success is how a whole archive silently fails to arrive."""
    from integrations.legal.bulk import seed_folder

    _docx(tmp_path / "real.docx")
    _pdf(tmp_path / "scan.pdf", with_text=False)

    res = seed_folder(tmp_path)
    assert res["ingested"] == 1, "the readable document was not indexed"
    empty = [e.get("name") or e.get("rel") or str(e) for e in res.get("empty", [])]
    assert any("scan.pdf" in str(e) for e in empty), (
        f"the scanned file was neither ingested nor reported as empty: {res}")
    assert not any("scan.pdf" in str(d.get("source", "")) for d in res["documents"]), (
        "a file with no extractable text was counted as an indexed document")


def test_an_unsupported_extension_is_refused_by_name(tmp_path):
    p = tmp_path / "notes.xlsx"
    p.write_bytes(b"not a document")
    with pytest.raises(ValueError, match="xlsx"):
        extract(str(p))
