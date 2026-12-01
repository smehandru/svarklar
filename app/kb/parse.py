"""Trekker ren tekst ut av opplastede filer (PDF, Word, tekst, Markdown, HTML)."""
from __future__ import annotations

import io
import re
from html.parser import HTMLParser

SUPPORTED = (".pdf", ".docx", ".txt", ".md", ".markdown", ".html", ".htm")


class UnsupportedFile(ValueError):
    pass


class _HtmlText(HTMLParser):
    _SKIP = {"script", "style", "noscript", "head"}
    _BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _restore_structure(text: str) -> str:
    """PDF-tekst kommer uten blanke linjer. En kort linje uten punktum som
    står rett etter et avsluttet avsnitt, er som regel en overskrift."""
    out: list[str] = []
    at_break = True
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            out.append("")
            at_break = True
            continue
        heading_like = (
            at_break
            and len(line) <= 70
            and len(line.split()) <= 9
            and line[-1] not in ".!?,;:"
            and (line[0].isupper() or line[0].isdigit())
        )
        if heading_like:
            out.extend(["", line, ""])
            at_break = True
        else:
            out.append(line)
            at_break = line[-1] in ".!?"
    return "\n".join(out)


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        try:
            pages.append(_restore_structure(page.extract_text() or ""))
        except Exception:  # enkelte sider kan være ødelagte; ta resten
            pages.append("")
    text = "\n\n".join(pages)
    # orddeling ved linjeskift: «pasient-\nsikkerhet» → «pasientsikkerhet»
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # enkle linjeskift inne i avsnitt blir mellomrom, doble beholdes
    text = re.sub(r"(?<![\n.!?:])\n(?!\n)", " ", text)
    return text


def _docx(data: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts: list[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            parts.append(txt)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(dict.fromkeys(cells)))
    return "\n\n".join(parts)


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(filename: str, data: bytes) -> str:
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        raw = _pdf(data)
    elif name.endswith(".docx"):
        raw = _docx(data)
    elif name.endswith((".html", ".htm")):
        parser = _HtmlText()
        parser.feed(_decode(data))
        raw = "".join(parser.parts)
    elif name.endswith((".txt", ".md", ".markdown")):
        raw = _decode(data)
    else:
        raise UnsupportedFile(
            "Filtypen støttes ikke. Bruk PDF, Word (.docx), tekst (.txt), Markdown eller HTML."
        )
    return normalize(raw)
