import hashlib
import io
import re
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache

from bs4 import BeautifulSoup
from lingua import Language as LinguaLanguage
from lingua import LanguageDetector, LanguageDetectorBuilder
from pypdf import PdfReader, apply_configuration
from pypdf.errors import PyPdfError

from campus_copilot.domain.models import InvalidDocument, Language

FORMATS = {"pdf", "html", "txt"}
HEADING = re.compile(r"^\s*(?:#{1,6}\s+(.+)|(.{3,84}):)\s*$")


@dataclass(frozen=True)
class Section:
    text: str
    heading: str | None = None
    page: int | None = None


@lru_cache(maxsize=1)
def _detector() -> LanguageDetector:
    return (
        LanguageDetectorBuilder.from_languages(LinguaLanguage.ENGLISH, LinguaLanguage.HUNGARIAN)
        .with_low_accuracy_mode()
        .build()
    )


def detect(text: str, default: Language = "en") -> Language:
    language = _detector().detect_language_of(text)
    if language is None:
        return default
    return "hu" if language == LinguaLanguage.HUNGARIAN else "en"


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(
        char for char in text if char in "\n\t" or not unicodedata.category(char).startswith("C")
    ).strip()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def validate_format(format_name: str, raw: bytes) -> None:
    if format_name not in FORMATS or not raw:
        raise InvalidDocument("Upload a nonempty .pdf, .html or .txt file")
    if format_name == "pdf":
        if not raw.startswith(b"%PDF-"):
            raise InvalidDocument("PDF signature is missing")
    elif raw.startswith(b"%PDF-") or b"\x00" in raw:
        raise InvalidDocument("Expected UTF-8 text or HTML")


def _numbered_sections(text: str, page: int | None = None) -> Iterator[Section]:
    heading: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        match = HEADING.fullmatch(line)
        if match:
            if lines:
                yield Section("\n".join(lines), heading, page)
            heading = match[1] or match[2]
            lines = []
        else:
            lines.append(line)
    if lines:
        yield Section("\n".join(lines), heading, page)


def _html_sections(text: str) -> Iterator[Section]:
    soup = BeautifulSoup(text, "html.parser")
    for node in soup(
        ["script", "style", "iframe", "object", "embed", "template", "noscript", "svg"]
    ):
        node.decompose()
    for node in soup.select("[hidden], [aria-hidden=true]"):
        node.decompose()
    headings: list[str] = []
    for node in soup(["h1", "h2", "h3", "h4", "h5", "h6"]):
        headings.append(node.get_text(" ", strip=True))
        node.replace_with("\n# " + headings[-1] + "\n")
    yield from _numbered_sections(soup.get_text("\n"))


def _pdf_sections(raw: bytes, max_pages: int, max_chars: int) -> Iterator[Section]:
    try:
        stream_limit = min(max_chars * 12, 8_000_000)
        with apply_configuration(
            disable_legacy_handling=True,
            jbig2dec_binary=None,
            zlib_maximum_output_length=stream_limit,
            lzw_maximum_output_length=stream_limit,
            run_length_maximum_output_length=stream_limit,
            brotli_maximum_output_length=stream_limit,
            array_based_stream_maximum_output_length=stream_limit,
            stream_decoding_work_maximum_length=stream_limit * 4,
            page_tree_maximum_page_entries=10_000,
        ):
            reader = PdfReader(
                io.BytesIO(raw),
                root_object_recovery_limit=1000,
                xref_stream_maximum_entries=200_000,
            )
            if reader.is_encrypted:
                raise InvalidDocument("Encrypted PDFs are unsupported")
            if len(reader.pages) > max_pages:
                raise InvalidDocument("PDF exceeds the configured page limit")
            for index, page in enumerate(reader.pages, 1):
                stream = page.get_contents()
                if stream is not None and len(stream.get_data()) > max_chars * 12:
                    raise InvalidDocument("PDF page has an oversized content stream")
                yield from _numbered_sections(page.extract_text() or "", index)
    except (PyPdfError, ValueError, RecursionError, OSError, TypeError) as exc:
        raise InvalidDocument("PDF could not be parsed") from exc


def parse(raw: bytes, format_name: str, max_pages: int, max_chars: int) -> list[Section]:
    validate_format(format_name, raw)
    if format_name == "pdf":
        sections = _pdf_sections(raw, max_pages, max_chars)
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidDocument("Text and HTML must be UTF-8") from exc
        if format_name == "html" and not re.search(r"<[A-Za-z][^>]*>", text):
            raise InvalidDocument("HTML markup is missing")
        sections = _html_sections(text) if format_name == "html" else _numbered_sections(text)
    result: list[Section] = []
    total = 0
    for part in sections:
        if content := clean(part.text):
            total += len(content) + len(part.heading or "")
            if total > max_chars:
                raise InvalidDocument("Extracted text exceeds the configured character limit")
            result.append(
                Section(content, clean(part.heading)[:250] if part.heading else None, part.page)
            )
    if not result:
        raise InvalidDocument("No extractable text. Scanned PDFs require OCR before upload.")
    return result


def chunk(
    sections: list[Section],
    *,
    strategy: str,
    size: int,
    overlap: int,
    fits: Callable[[str], bool],
    limit: int,
) -> list[Section]:
    results: list[Section] = []
    for section in sections:
        words = section.text.split()
        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            if strategy == "recursive" and end < len(words):
                boundaries = [
                    i
                    for i in range(start + size // 2, end)
                    if words[i - 1].endswith((".", "!", "?", ";"))
                ]
                if boundaries:
                    end = boundaries[-1]
            text = " ".join(words[start:end])
            while not fits(text) and end > start + 1:
                end -= max(1, (end - start) // 5)
                text = " ".join(words[start:end])
            if not fits(text):
                raise InvalidDocument("A passage contains a word longer than the model input limit")
            results.append(Section(text, section.heading, section.page))
            if len(results) > limit:
                raise InvalidDocument("Document exceeds the configured chunk limit")
            if end == len(words):
                break
            start = end - min(overlap, (end - start) // 2)
    return results
