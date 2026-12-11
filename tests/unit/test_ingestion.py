from io import BytesIO

import pytest
from reportlab.pdfgen import canvas

from campus_copilot.ai.ingestion import Section, chunk, clean, digest, parse
from campus_copilot.domain.models import InvalidDocument


def test_normalization_and_hash() -> None:
    assert clean("o\u030b\r\nű\x00") == "ő\nű"
    assert digest(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_html_has_headings_and_removes_active_content() -> None:
    sections = parse(
        "<h1>Könyvtár</h1><p>Hétfő</p><script>hidden test content</script><iframe>hidden</iframe>".encode(),
        "html",
        5,
        4000,
    )
    assert sections == [Section("Hétfő", "Könyvtár")]


def test_pdf_page_metadata_and_scanned_message() -> None:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(35, 700, "Credit policy")
    pdf.showPage()
    pdf.drawString(35, 700, "Examination rules")
    pdf.save()
    assert [row.page for row in parse(buffer.getvalue(), "pdf", 5, 4000)] == [1, 2]
    with pytest.raises(InvalidDocument, match="page limit"):
        parse(buffer.getvalue(), "pdf", 1, 4000)
    scanned = BytesIO()
    blank = canvas.Canvas(scanned)
    blank.rect(5, 5, 10, 10)
    blank.save()
    with pytest.raises(InvalidDocument, match="No extractable text"):
        parse(scanned.getvalue(), "pdf", 5, 4000)


@pytest.mark.parametrize(
    ("payload", "format_name"),
    [(b"BROKEN", "pdf"), (b"\x00", "txt"), (b"\xff", "html"), (b"text", "exe")],
)
def test_bad_files(payload: bytes, format_name: str) -> None:
    with pytest.raises(InvalidDocument):
        parse(payload, format_name, 4, 4000)


def test_fixed_and_recursive_chunking_preserve_overlap_and_metadata() -> None:
    sections = [Section("One two three. Four five six seven eight nine ten.", "Rules", 3)]

    def fits(value: str) -> bool:
        return len(value.split()) <= 5

    fixed = chunk(sections, strategy="fixed", size=5, overlap=1, fits=fits, limit=10)
    recursive = chunk(sections, strategy="recursive", size=5, overlap=1, fits=fits, limit=10)
    assert fixed[0].text == "One two three. Four five"
    assert fixed[1].text.startswith("five")
    assert recursive[0] == Section("One two three.", "Rules", 3)
    assert all(row.page == 3 and row.heading == "Rules" for row in recursive)


def test_chunk_token_budget_and_count_limits() -> None:
    with pytest.raises(InvalidDocument, match="word longer"):
        chunk(
            [Section("too-long")],
            strategy="fixed",
            size=2,
            overlap=0,
            fits=lambda _: False,
            limit=10,
        )
    with pytest.raises(InvalidDocument, match="chunk limit"):
        chunk([Section("a b c")], strategy="fixed", size=1, overlap=0, fits=bool, limit=2)
