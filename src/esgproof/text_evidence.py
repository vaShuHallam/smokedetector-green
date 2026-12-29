"""Text evidence: report passages retrieved per claim and judged by an LLM.

KPI evidence can only confirm claims that carry a figure. Most ESG claims are
qualitative ("Starbucks partnered with Volvo to install EV chargers"), so this
module adds the report's own text as evidence:

1. `TextIndex` splits each report page into short passages and ranks them per
   company with BM25 (no extra dependencies).
2. `StanceJudge` asks an LLM, in one call per claim, whether each of the top
   passages supports, contradicts or is neutral to the claim, and to quote the
   exact sentence it relies on.
3. A stance is kept only if its quote occurs verbatim in the passage; neutral
   passages are dropped, so retrieval alone never counts as evidence.

The judge's stance is an LLM judgement; the proof records the quote and page so
a reader can check it. Labels and reason codes are still computed in code.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from .extract.llm import LLMClient
from .retrieval import EvidenceItem
from .schema import Claim, SourceType, Stance

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("""a an and are as at be by for from has have in is it its of on or our that the their this to was we were will with
which who also more than into over per not all any can new one two""".split())
_PAGE_FILE = re.compile(r"^(?P<doc>.+?)_page_(?P<page>\d+)\.txt$")
_TEXT_FOLDER = re.compile(r"^(?P<company>.+)_(?P<year>\d{4})_text$")


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


class TextPassage(BaseModel):
    id: str
    org: str
    document_id: str
    year: int
    page: int
    text: str


def chunk_page(text: str, max_chars: int = 900) -> list[str]:
    """Split a page into passages of whole sentences, at most ~max_chars each."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    chunks, cur = [], ""
    for s in (x.strip() for x in sentences):
        if not s:
            continue
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        chunks.append(cur)
    return [c for c in chunks if len(c) >= 40]


class TextIndex:
    """BM25 over passages, searched within one organisation."""

    def __init__(self, passages: list[TextPassage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        self.by_org: dict[str, list[int]] = defaultdict(list)
        self.tf: list[Counter] = []
        self.len: list[int] = []
        df: Counter = Counter()
        for i, p in enumerate(passages):
            toks = _tokens(p.text)
            tf = Counter(toks)
            self.tf.append(tf)
            self.len.append(len(toks))
            df.update(tf.keys())
            self.by_org[p.org].append(i)
        n = max(1, len(passages))
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.avg_len = (sum(self.len) / n) if passages else 1.0

    def search(self, org: str, query: str, k: int = 3) -> list[TextPassage]:
        q = set(_tokens(query))
        scored = []
        for i in self.by_org.get(org, []):
            tf, length = self.tf[i], self.len[i]
            score = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [self.passages[i] for _, i in scored[:k]]

    def orgs(self) -> list[str]:
        return sorted(self.by_org)


def load_emeraldmind_text(text_dir: str | Path, org_ids: Optional[dict[str, str]] = None,
                          max_chars: int = 900) -> TextIndex:
    """Index EmeraldMind's `text.tar.gz` (unpacked): <company>_<year>_text/<doc>_page_<n>.txt."""
    from .adapters.emeraldmind import ORG_IDS

    mapping = {**ORG_IDS, **(org_ids or {})}
    passages: list[TextPassage] = []
    for folder in sorted(p for p in Path(text_dir).rglob("*_text") if p.is_dir()):
        m = _TEXT_FOLDER.match(folder.name)
        if not m:
            continue
        company, year = m["company"], int(m["year"])
        org, doc_id = mapping.get(company, company), f"{company}_{year}"
        for f in sorted(folder.glob("*.txt")):
            pm = _PAGE_FILE.match(f.name)
            if not pm:
                continue
            page = int(pm["page"])
            text = f.read_text(encoding="utf-8", errors="replace")
            for j, chunk in enumerate(chunk_page(text, max_chars)):
                passages.append(TextPassage(id=f"{doc_id}:p{page}:{j}", org=org, document_id=doc_id,
                                            year=year, page=page, text=chunk))
    return TextIndex(passages)


# --------------------------------------------------------------------------
# Stance judging
# --------------------------------------------------------------------------

JUDGE_SYSTEM = """You check sustainability claims against passages from the company's own report.

For each numbered passage decide its stance towards the claim:
- "supports": the passage states the same fact, action or figure the claim makes.
- "contradicts": the passage states something incompatible with the claim (a different figure, a narrower scope, a missed target).
- "neutral": the passage is on a related topic but neither confirms nor refutes the claim.
Mentioning the same topic is not support. A vague restatement of the same aspiration is not support for a specific claim.

For "supports" or "contradicts", copy the single most relevant sentence from that passage, verbatim, into "quote".
Reply with JSON only: {"judgements": [{"passage": 1, "stance": "supports", "quote": "..."}, ...]}"""


def judge_prompt(claim: str, passages: list[TextPassage]) -> str:
    body = "\n\n".join(f"[{i}] (page {p.page})\n{p.text}" for i, p in enumerate(passages, start=1))
    return f"Claim:\n{claim}\n\nPassages:\n{body}"


def _verbatim(quote: str, text: str) -> Optional[str]:
    quote = quote.strip().strip('"')
    if not quote:
        return None
    if quote in text:
        return quote
    pattern = r"\s+".join(re.escape(t) for t in quote.split())
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return text[m.start():m.end()] if m else None


class StanceJudge:
    def __init__(self, client: LLMClient, allow_contradicts: bool = True):
        self.client = client
        self.allow_contradicts = allow_contradicts  # False: passages may only support (contradictions come from KPI data)
        self.dropped_quotes = 0

    def judge(self, claim: Claim, passages: list[TextPassage]) -> list[tuple[TextPassage, Stance, str]]:
        if not passages:
            return []
        reply = self.client.complete_json(JUDGE_SYSTEM, judge_prompt(claim.span, passages))
        items = reply.get("judgements", []) if isinstance(reply, dict) else (reply if isinstance(reply, list) else [])
        out = []
        for j in items:
            try:
                idx = int(j.get("passage")) - 1
                stance = Stance(str(j.get("stance", "neutral")).lower())
            except (TypeError, ValueError):
                continue
            if not 0 <= idx < len(passages) or stance == Stance.NEUTRAL:
                continue
            if stance == Stance.CONTRADICTS and not self.allow_contradicts:
                continue
            quote = _verbatim(str(j.get("quote", "")), passages[idx].text)
            if quote is None:
                self.dropped_quotes += 1  # unverifiable quote: do not trust the stance
                continue
            out.append((passages[idx], stance, quote))
        return out


def passage_evidence(claim: Claim, judged: list[tuple[TextPassage, Stance, str]]) -> list[EvidenceItem]:
    items = []
    for p, stance, quote in judged:
        has_figure = bool(re.search(r"\d", quote))
        items.append(EvidenceItem(
            node_id=p.id,
            kind="Passage",
            path=[p.org, "PUBLISHED", p.document_id, "PAGE", str(p.page)],
            text=quote,
            entities=[p.org],
            document_id=p.document_id,
            page=p.page,
            source_type=SourceType.SELF_REPORTED,
            evidence_year=p.year,
            specificity="figure_only" if has_figure else "qualitative",
            stance=stance,
        ))
    return items
