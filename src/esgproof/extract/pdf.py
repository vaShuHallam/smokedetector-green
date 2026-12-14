"""Parse an ESG report PDF into passages with page numbers and character offsets.

Offsets index into `ParsedReport.text`, the whole report's normalised text,
so every claim span can be traced back to its exact position and page.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

_WS = re.compile(r"[ \t ]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_PARA_SPLIT = re.compile(r"\n\s*\n")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


class Passage(BaseModel):
    id: str
    page: int
    text: str
    char_start: int
    char_end: int


class ParsedReport(BaseModel):
    report_id: str
    source: Optional[str] = None
    text: str
    page_spans: list[tuple[int, int, int]]  # (page, start, end) into `text`
    passages: list[Passage]

    def page_of(self, offset: int) -> Optional[int]:
        for page, start, end in self.page_spans:
            if start <= offset < end:
                return page
        return None


def normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = [_WS.sub(" ", ln).strip() for ln in text.split("\n")]
    # Join wrapped lines inside a paragraph; keep blank lines as paragraph breaks.
    out, buf = [], []
    for ln in lines:
        if ln:
            buf.append(ln)
        elif buf:
            out.append(" ".join(buf))
            buf = []
    if buf:
        out.append(" ".join(buf))
    return "\n\n".join(out)


def _chunks(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    chunks, cur = [], ""
    for sent in _SENT_SPLIT.split(paragraph):
        if cur and len(cur) + 1 + len(sent) > max_chars:
            chunks.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}" if cur else sent
    if cur:
        chunks.append(cur)
    return chunks


def build_report(pages: list[str], report_id: str, source: Optional[str] = None, max_chars: int = 1500) -> ParsedReport:
    """Assemble normalised page texts into one report with passages."""
    text_parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    passages: list[Passage] = []
    cursor = 0
    for page_no, raw in enumerate(pages, start=1):
        page_text = normalise(raw)
        if text_parts:
            text_parts.append("\n\n")
            cursor += 2
        start = cursor
        text_parts.append(page_text)
        cursor += len(page_text)
        page_spans.append((page_no, start, cursor))

        pos = 0  # search position within page_text
        for para in _PARA_SPLIT.split(page_text):
            for chunk in _chunks(para, max_chars):
                if not chunk.strip():
                    continue
                local = page_text.find(chunk, pos)
                if local == -1:  # cannot happen for chunks cut from page_text
                    continue
                passages.append(
                    Passage(
                        id=f"{report_id}#p{len(passages):04d}",
                        page=page_no,
                        text=chunk,
                        char_start=start + local,
                        char_end=start + local + len(chunk),
                    )
                )
                pos = local + len(chunk)
    return ParsedReport(report_id=report_id, source=source, text="".join(text_parts), page_spans=page_spans, passages=passages)


def parse_pdf(path: str | Path, report_id: Optional[str] = None, max_chars: int = 1500) -> ParsedReport:
    from pypdf import PdfReader  # imported here so the core package does not need it

    path = Path(path)
    reader = PdfReader(str(path))
    pages = [(p.extract_text() or "") for p in reader.pages]
    return build_report(pages, report_id or path.stem, source=str(path), max_chars=max_chars)


def parse_text(text: str, report_id: str = "text", max_chars: int = 1500) -> ParsedReport:
    """Treat form-feed characters as page breaks; useful for tests and .txt reports."""
    return build_report(text.split("\f"), report_id, max_chars=max_chars)
