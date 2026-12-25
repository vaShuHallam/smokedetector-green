"""Claim decomposition and typing: passages -> validated `Claim` objects.

Two extractors share one interface and one validator:
- `LLMExtractor`: prompts an LLM to split a passage into atomic claims.
- `HeuristicExtractor`: rule-based, no API key; a baseline and a demo fallback.

The validator is the important part for explainability: a claim is kept only
if its span occurs verbatim in the passage, so every proof points at real text.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field, ValidationError, field_validator

from ..schema import Claim, ClaimType
from .llm import LLMClient
from .pdf import Passage, ParsedReport

# --------------------------------------------------------------------------
# Environmental pre-filter (cheap, keeps LLM calls down)
# --------------------------------------------------------------------------

ENV_TERMS = [
    "emission", "ghg", "co2", "carbon", "climate", "net zero", "net-zero", "scope 1", "scope 2", "scope 3",
    "renewable", "energy", "water", "waste", "recycl", "packaging", "plastic", "biodiversity", "deforestation",
    "offset", "neutral", "sustainab", "environment", "green", "eco-", "pollut", "circular",
]


def is_environmental(text: str, terms: Optional[list[str]] = None) -> bool:
    low = text.lower()
    return any(t in low for t in (terms or ENV_TERMS))


# --------------------------------------------------------------------------
# Extractor interface and raw claim shape
# --------------------------------------------------------------------------


def parse_year(value) -> Optional[int]:
    """Read a reporting year from what a model returns: 2022, "2022", "FY2022", "2022-2023" (-> 2022)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if 1900 < value < 2100 else None
    m = re.search(r"(19|20)\d\d", str(value))
    return int(m.group(0)) if m else None


class RawClaim(BaseModel):
    """What an extractor returns before validation."""

    span: str
    claim_type: str
    kpis: list[str] = Field(default_factory=list)
    scopes: list[int] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    claimed_value: Optional[float] = None
    claimed_unit: Optional[str] = None
    claimed_boundary: Optional[str] = None
    claimed_reduction_tco2e: Optional[float] = None
    neutrality: bool = False
    period: Optional[int] = None

    @field_validator("period", mode="before")
    @classmethod
    def _year(cls, v):
        return parse_year(v)


class Extractor(Protocol):
    name: str

    def extract(self, passage: str, org_name: str, period: int, kpi_names: list[str]) -> list[dict]: ...


SYSTEM_PROMPT = """You extract sustainability claims from corporate ESG report text for a fact-checking system.

Split the passage into atomic claims: each claim states one checkable thing a company asserts about its own environmental performance, targets, certifications, comparisons, offsets, or values. Ignore headings, definitions, methodology notes and statements about third parties.

Rules:
- "span" MUST be copied verbatim from the passage (an exact substring, usually a sentence or clause). Never paraphrase.
- "claim_type" is one of: kpi, target, certification, comparative, offset, vague.
  kpi = a reported figure or measured outcome; target = a future commitment; certification = a label/standard;
  comparative = better than peers/industry; offset = neutrality or offset-based claims; vague = aspirational wording with no measurable content.
- "kpis": only names from the KPI list provided; [] if none fits.
- "scopes": GHG scopes the claim covers, e.g. [1, 2]; [] if not about emissions.
- "claimed_value" as a plain number (convert "1.2 million" to 1200000), with "claimed_unit" (tCO2e, %, MWh, m3, t).
- "claimed_boundary" only if the text states one (e.g. "group-wide", "operational control").
- "neutrality": true for carbon neutral / net zero achieved / climate neutral claims.
- "period": the year the claim speaks for, if stated.
Reply with JSON only: {"claims": [ ... ]}. If there are no claims, reply {"claims": []}."""


def user_prompt(passage: str, org_name: str, period: int, kpi_names: list[str]) -> str:
    return (
        f"Company: {org_name}\nReporting year: {period}\n"
        f"KPI list: {json.dumps(kpi_names)}\n\n"
        f"Passage:\n<<<\n{passage}\n>>>"
    )


class LLMExtractor:
    name = "llm"

    def __init__(self, client: LLMClient):
        self.client = client

    def extract(self, passage: str, org_name: str, period: int, kpi_names: list[str]) -> list[dict]:
        reply = self.client.complete_json(SYSTEM_PROMPT, user_prompt(passage, org_name, period, kpi_names))
        if isinstance(reply, dict):
            return list(reply.get("claims", []))
        if isinstance(reply, list):
            return reply
        return []


# --------------------------------------------------------------------------
# Heuristic baseline
# --------------------------------------------------------------------------

_SENT = re.compile(r"\S.*?(?:[.!?](?=\s|$)|$)", re.S)  # does not split "1.2"
_NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(million|bn|billion|thousand)?\s*(%|tco2e|tonnes co2e|t co2e|mwh|gwh|m3|m³|tonnes|t\b)?", re.I)
_YEAR = re.compile(r"\b(20\d\d)\b")
_TARGET = re.compile(r"\b(will|aim|aims|target|targets|commit|commits|committed|pledge|by 20\d\d)\b", re.I)
_OFFSET = re.compile(r"\b(carbon[- ]neutral|climate[- ]neutral|net[- ]zero (?:achieved|operations)|offset)", re.I)
_COMPARE = re.compile(r"\b(industry[- ]leading|best[- ]in[- ]class|leader|better than|more than (?:our )?peers)\b", re.I)
_CERT = re.compile(r"\b(certified|certification|FSC|ISO 14001|B Corp|ecolabel)\b", re.I)
_SCOPE = re.compile(r"scope\s*([123])", re.I)
_MULT = {"thousand": 1e3, "million": 1e6, "bn": 1e9, "billion": 1e9}
_UNITS = {"%": "%", "tco2e": "tCO2e", "tonnes co2e": "tCO2e", "t co2e": "tCO2e", "mwh": "MWh", "gwh": "GWh",
          "m3": "m3", "m³": "m3", "tonnes": "t", "t": "t"}

KPI_KEYWORDS = [
    (re.compile(r"renewable", re.I), "energy_renewable_share"),
    (re.compile(r"energy (?:use|consumption)", re.I), "energy_consumption"),
    (re.compile(r"water withdraw", re.I), "water_withdrawal"),
    (re.compile(r"water intensity", re.I), "water_intensity"),
    (re.compile(r"recycl\w* (?:rate|share)|waste (?:recycled|diverted)", re.I), "waste_recycled_share"),
    (re.compile(r"packaging", re.I), "packaging_recyclable_share"),
    (re.compile(r"\bwaste\b", re.I), "waste_total"),
]


def _kpis_for(sentence: str, kpi_names: list[str]) -> tuple[list[str], list[int]]:
    scopes = sorted({int(s) for s in _SCOPE.findall(sentence)})
    kpis: list[str] = []
    if scopes:
        kpis = [f"ghg_scope{s}" for s in scopes]
    elif re.search(r"\b(emissions|ghg|carbon footprint)\b", sentence, re.I):
        kpis = ["ghg_total"]
    if not kpis:
        for pattern, kpi in KPI_KEYWORDS:
            if pattern.search(sentence):
                kpis = [kpi]
                break
    return [k for k in kpis if k in kpi_names], scopes


class HeuristicExtractor:
    """Sentence-level rules. Deliberately simple: it is the baseline the LLM must beat."""

    name = "heuristic"

    def __init__(self, vague_terms: Optional[list[str]] = None):
        self.vague_terms = vague_terms or []

    def extract(self, passage: str, org_name: str, period: int, kpi_names: list[str]) -> list[dict]:
        out = []
        for m in _SENT.finditer(passage):
            sent = m.group(0).strip()
            if len(sent) < 15 or not is_environmental(sent):
                continue
            kpis, scopes = _kpis_for(sent, kpi_names)
            value, unit = None, None
            for nm in _NUMBER.finditer(sent):
                if nm.group(3) or nm.group(2):
                    raw = float(nm.group(1).replace(",", ""))
                    if 1900 < raw < 2100 and not nm.group(3):
                        continue  # a year, not a value
                    value = raw * _MULT.get((nm.group(2) or "").lower(), 1)
                    unit = _UNITS.get((nm.group(3) or "").lower().strip())
                    break
            years = [int(y) for y in _YEAR.findall(sent)]
            if _OFFSET.search(sent):
                ctype = "offset"
            elif _TARGET.search(sent) and any(y > period for y in years):
                ctype = "target"
            elif _CERT.search(sent):
                ctype = "certification"
            elif _COMPARE.search(sent):
                ctype = "comparative"
            elif value is not None and kpis:
                ctype = "kpi"
            elif any(t.lower() in sent.lower() for t in self.vague_terms):
                ctype = "vague"
            else:
                continue
            out.append(
                {
                    "span": sent,
                    "claim_type": ctype,
                    "kpis": kpis,
                    "scopes": scopes,
                    "entities": [org_name, *kpis],
                    "claimed_value": value,
                    "claimed_unit": unit,
                    "neutrality": ctype == "offset" and bool(re.search(r"neutral", sent, re.I)),
                    "period": next((y for y in years if y <= period), None),
                }
            )
        return out


# --------------------------------------------------------------------------
# Validation and the extraction run
# --------------------------------------------------------------------------


class DroppedClaim(BaseModel):
    passage_id: str
    reason: str
    raw: dict[str, Any]


class ExtractionResult(BaseModel):
    report_id: str
    extractor: str
    n_passages: int
    n_passages_sent: int
    claims: list[Claim]
    dropped: list[DroppedClaim]


def _locate(span: str, passage: Passage) -> Optional[tuple[int, int]]:
    """(start, end) of `span` in the passage: exact, then whitespace/case-insensitive."""
    idx = passage.text.find(span)
    if idx != -1:
        return idx, idx + len(span)
    pattern = r"\s+".join(re.escape(tok) for tok in span.split())
    m = re.search(pattern, passage.text, flags=re.IGNORECASE) if pattern else None
    return (m.start(), m.end()) if m else None


def validate(raw: dict, passage: Passage, report: ParsedReport, org: str, period: int,
             kpi_names: list[str], claim_no: int) -> tuple[Optional[Claim], Optional[str]]:
    try:
        rc = RawClaim.model_validate(raw)
    except ValidationError as exc:
        return None, f"invalid shape: {exc.errors()[0]['msg']}"
    try:
        ctype = ClaimType(rc.claim_type.strip().lower())
    except ValueError:
        return None, f"unknown claim_type {rc.claim_type!r}"
    loc = _locate(rc.span.strip(), passage)
    if loc is None:
        return None, "span not found verbatim in passage"
    exact = passage.text[loc[0] : loc[1]]  # always the report's own text
    kpis = [k for k in rc.kpis if k in kpi_names]
    start = passage.char_start + loc[0]
    claim = Claim(
        id=f"{report.report_id}#c{claim_no:03d}",
        org=org,
        report_id=report.report_id,
        span=exact,
        char_start=start,
        char_end=start + len(exact),
        page=passage.page,
        claim_type=ctype,
        period=min(rc.period or period, period),  # a future year is a target year, not the reporting period
        kpis=kpis,
        scopes=rc.scopes,
        entities=rc.entities,
        claimed_value=rc.claimed_value,
        claimed_unit=rc.claimed_unit,
        claimed_boundary=rc.claimed_boundary,
        claimed_reduction_tco2e=rc.claimed_reduction_tco2e,
        neutrality=rc.neutrality,
    )
    return claim, None


def extract_claims(
    report: ParsedReport,
    extractor: Extractor,
    cfg: dict,
    org: str,
    period: int,
    org_name: Optional[str] = None,
    prefilter: bool = True,
    max_passages: Optional[int] = None,
) -> ExtractionResult:
    kpi_names = list(cfg.get("kpis", {}).keys())
    claims: list[Claim] = []
    dropped: list[DroppedClaim] = []
    seen_spans: set[tuple[int, int]] = set()
    sent = 0
    for passage in report.passages:
        if prefilter and not is_environmental(passage.text):
            continue
        if max_passages is not None and sent >= max_passages:
            break
        sent += 1
        for raw in extractor.extract(passage.text, org_name or org, period, kpi_names):
            claim, why = validate(raw, passage, report, org, period, kpi_names, len(claims) + 1)
            if claim is None:
                dropped.append(DroppedClaim(passage_id=passage.id, reason=why or "", raw=raw))
                continue
            key = (claim.char_start, claim.char_end)
            if key in seen_spans:
                continue
            seen_spans.add(key)
            claims.append(claim)
    return ExtractionResult(
        report_id=report.report_id,
        extractor=extractor.name,
        n_passages=len(report.passages),
        n_passages_sent=sent,
        claims=claims,
        dropped=dropped,
    )
