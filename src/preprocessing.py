"""Extract ordered source units and prepare sentence and token boundaries."""

import io
import re
import time
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Callable

import spacy

MAX_UPLOAD = 25 * 1024 * 1024
MAX_EXPANDED_PPTX = 250 * 1024 * 1024
PAGE_NUMBER = re.compile(r"(?:page\s+\d+(?:\s+(?:of|/)\s+\d+)?|\d+\s*/\s*\d+)", re.I)
REFERENCE_HEADING = re.compile(r"(?im)^[ \t]*(?:[\dIVX]+\.?[ \t]*)?(?:references|bibliography)[ \t]*$")
HEADING_WORDS = 12


@dataclass(frozen=True)
class SourceUnit:
    text: str
    reference: str


@dataclass(frozen=True)
class Document:
    name: str
    units: tuple[SourceUnit, ...]
    warnings: tuple[str, ...] = ()
    seconds: float = 0.0

    @property
    def text(self) -> str:
        return "\n\n".join(unit.text for unit in self.units)

    @cached_property
    def words(self) -> int:
        return word_count(self.text)  # Counted once; the app reruns on every click.


class DocumentError(ValueError):
    """The uploaded file could not be read as supported study material."""


@lru_cache(maxsize=1)
def sentence_pipeline():
    pipeline = spacy.blank("en")
    pipeline.add_pipe("sentencizer")
    pipeline.max_length = MAX_UPLOAD
    return pipeline


def sentences(document: Document) -> list[SourceUnit]:
    output = []
    pipeline = sentence_pipeline()
    for unit in document.units:
        # Line breaks from slides often delimit fragments without punctuation.
        for paragraph in filter(str.strip, unit.text.split("\n\n")):
            output.extend(
                SourceUnit(span.text.strip(), unit.reference)
                for span in pipeline(paragraph).sents if span.text.strip()
            )
    return output


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u00ad\u200b]", "", text)
    text = re.sub(r"(?m)^\s*([•●○▪◦‣]|[-*](?=[ \t]))[ \t]*", "\n\n", text)
    text = _split_headings(text)
    paragraphs = re.split(r"\n[ \t]*\n+", text)
    return "\n\n".join(clean for part in paragraphs if (clean := " ".join(part.split())))


def _split_headings(text: str) -> str:
    """A short line without ending punctuation, between a finished sentence and a capitalised line, is a heading."""
    lines = text.split("\n")
    output, before = [], ""
    for i, line in enumerate(lines):
        stripped = line.strip()
        after = lines[i + 1].strip() if i + 1 < len(lines) else ""
        # The neighbour checks keep wrapped lines of narrow columns glued to their sentence.
        if (stripped and len(stripped.split()) <= HEADING_WORDS and stripped[-1] not in ".!?:;,"
                and (stripped[0].isupper() or stripped[0].isdigit())
                and (not before or before[-1] in ".!?:") and (not after or after[0].isupper() or after[0].isdigit())):
            line = f"\n{line}\n"
        output.append(line)
        before = stripped
    return "\n".join(output)


def _drop_reference_list(pages: list[str]) -> tuple[list[str], bool]:
    """Cut at a References or Bibliography heading in the second half of the document."""
    total, seen = sum(map(len, pages)), 0
    for index, page in enumerate(pages):
        for match in REFERENCE_HEADING.finditer(page):
            if 2 * (seen + match.start()) >= total:
                return [*pages[:index], page[:match.start()]], True
        seen += len(page)
    return pages, False


def _page_text(page) -> str:
    """Page text in stream order, with each table written once as 'cell | cell' rows where it starts."""
    import pymupdf

    try:
        tables = page.find_tables().tables
    except Exception:
        return page.get_text()
    if not tables:
        return page.get_text()
    areas = [pymupdf.Rect(table.bbox) for table in tables]
    written, parts = set(), []

    def rows(table):
        cells = ([" ".join((cell or "").split()) for cell in row] for row in table.extract())
        return "\n\n" + "\n\n".join(" | ".join(filter(None, row)) for row in cells if any(row)) + "\n\n"

    for block in page.get_text("blocks"):
        if block[6] != 0:
            continue  # image block
        middle = pymupdf.Point((block[0] + block[2]) / 2, (block[1] + block[3]) / 2)
        inside = next((i for i, area in enumerate(areas) if middle in area), None)
        if inside is None:
            parts.append(block[4])
        elif inside not in written:
            written.add(inside)
            parts.append(rows(tables[inside]))
    parts.extend(rows(table) for i, table in enumerate(tables) if i not in written)
    return "\n".join(parts)


def _drop_running_margins(pages: list[str]) -> tuple[list[str], int]:
    lines = [[line.strip() for line in page.splitlines()] for page in pages]
    nonempty = [[i for i, line in enumerate(page) if line] for page in lines]
    limits = [ids for ids in nonempty if len(ids) >= 3]
    repeated = []
    for edge in (0, -1):
        counts = Counter(lines[i][ids[edge]].casefold() for i, ids in enumerate(nonempty)
                         if len(ids) >= 3 and len(lines[i][ids[edge]]) <= 100)
        repeated.append({key for key, count in counts.items()
                         if count >= 3 and 2 * count >= len(limits)})
    cleaned, removed = [], 0
    for number, (page, ids) in enumerate(zip(lines, nonempty), 1):
        if len(ids) >= 2:
            for edge, known in zip((0, -1), repeated):
                index = ids[edge]
                value = page[index].casefold()
                if (len(ids) >= 3 and value in known) or PAGE_NUMBER.fullmatch(value) or (
                    edge == -1 and value.isdecimal() and int(value) == number
                ):
                    page[index] = ""
                    removed += 1
        cleaned.append("\n".join(page))
    return cleaned, removed


def _pdf(data: bytes) -> tuple[list[str], list[str]]:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise DocumentError("The PDF is password protected.")
        pages = [_page_text(page) for page in pdf]
        warnings = [f"Page {i} has no selectable text. It may be blank or scanned. OCR is unavailable."
                    for i, page in enumerate(pages, 1) if not page.strip()]
    cleaned, removed = _drop_running_margins(pages)
    if removed:
        warnings.append(f"Removed {removed} repeated margin or page-number lines from the PDF.")
    return cleaned, warnings


def _pptx(data: bytes) -> tuple[list[str], list[str]]:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER

    with zipfile.ZipFile(io.BytesIO(data)) as package:
        if sum(item.file_size for item in package.infolist()) > MAX_EXPANDED_PPTX:
            raise DocumentError("The PowerPoint file expands beyond the 250 MB processing limit.")
        if "ppt/presentation.xml" not in package.namelist():
            raise DocumentError("The file is missing the PowerPoint presentation part.")

    def shape_content(shapes):
        for shape in sorted(shapes, key=lambda item: (item.top, item.left)):
            if shape.is_placeholder and shape.placeholder_format.type in {
                PP_PLACEHOLDER.HEADER, PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.SLIDE_NUMBER
            }:
                continue
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                yield from shape_content(shape.shapes)
            elif shape.has_text_frame:
                yield from (p.text for p in shape.text_frame.paragraphs)
            elif shape.has_table:
                for row in shape.table.rows:
                    yield " | ".join(cell.text for cell in row.cells if not cell.is_spanned)

    slides, warnings = [], []
    for number, slide in enumerate(Presentation(io.BytesIO(data)).slides, 1):
        body = "\n\n".join(filter(str.strip, shape_content(slide.shapes)))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                body += "\n\n" + notes
        slides.append(body)
        if not body.strip():
            warnings.append(f"Slide {number} has no readable text. Images are excluded from extraction.")
    return slides, warnings


def extract(filename: str, data: bytes) -> Document:
    started = time.perf_counter()
    extension = Path(filename).suffix.lower()
    if extension not in {".pdf", ".pptx", ".txt"}:
        raise DocumentError("Upload a PDF, PPTX, or TXT file.")
    if not data or len(data) > MAX_UPLOAD:
        raise DocumentError("The file must contain data and be at most 25 MB.")
    try:
        if extension == ".pdf":
            if b"%PDF-" not in data[:1024]:
                raise DocumentError("The file does not have a PDF signature.")
            pages, warnings = _pdf(data)
            kind = "Page"
        elif extension == ".pptx":
            pages, warnings = _pptx(data)
            kind = "Slide"
        else:
            encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            text = data.decode(encoding)
            if any(ord(char) < 32 and char not in "\t\r\n\f" for char in text):
                raise DocumentError("The text file contains binary control characters.")
            text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
            pages, warnings = re.split(r"\n[ \t]*\n+", text), []
            kind = "Paragraph"
    except DocumentError:
        raise
    except UnicodeDecodeError as exc:
        raise DocumentError("Save the text file as UTF-8 or BOM-marked UTF-16 and retry.") from exc
    except Exception as exc:
        raise DocumentError(f"Could not read {extension.upper()} ({type(exc).__name__}). Check that the file opens normally.") from exc
    pages, cut = _drop_reference_list(pages)
    if cut:
        warnings.append(f"Left out the reference list and everything after it, from {kind.lower()} {len(pages)} on.")
    units = tuple(SourceUnit(clean, f"{kind} {i}") for i, page in enumerate(pages, 1)
                  if (clean := _clean(page)))
    if not units:
        detail = " ".join(warnings[:6])
        raise DocumentError(f"No readable text was extracted. {detail}".strip())
    if extension in {".pdf", ".pptx"}:
        warnings.append("Images and visual content require manual review. Reading order can differ in complex layouts.")
    return Document(filename, units, tuple(warnings), time.perf_counter() - started)


def word_count(text: str) -> int:
    return len(re.findall(r"\b[^\W_]+(?:['’\-][^\W_]+)*\b", text))


@dataclass(frozen=True)
class Chunk:
    text: str
    references: tuple[str, ...]


def chunk_sentences(
    units: list[SourceUnit], fits: Callable[[str], bool],
) -> list[Chunk]:
    """Greedily pack sentences and split oversized ones without dropping characters."""
    chunks, pieces, references = [], [], []

    def flush():
        if pieces:
            chunks.append(Chunk(" ".join(pieces), tuple(dict.fromkeys(references))))
            pieces.clear()
            references.clear()

    for unit in units:
        remaining = unit.text.strip()
        while remaining:
            joined = " ".join([*pieces, remaining])
            if fits(joined):
                pieces.append(remaining)
                references.append(unit.reference)
                break
            if pieces:
                flush()
                continue
            lo, hi = 0, len(remaining)
            while hi - lo > 1:
                mid = (hi + lo) // 2
                if fits(remaining[:mid]):
                    lo = mid
                else:
                    hi = mid
            if lo == 0:
                raise ValueError("The token budget leaves no room for source characters.")
            space = remaining.rfind(" ", 0, lo + 1)
            end = space if space > lo // 2 else lo
            chunks.append(Chunk(remaining[:end].strip(), (unit.reference,)))
            remaining = remaining[end:].lstrip()
    flush()
    return chunks
