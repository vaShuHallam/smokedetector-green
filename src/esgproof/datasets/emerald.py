"""EmeraldData benchmark (Kaoukis et al., WWW 2026; CC-BY-4.0).

Expected CSV columns: unique_id, claim, gold_label, company, justification.
gold_label is `greenwashing` or `not_greenwashing`. The justifications are
LLM-written and name a greenwashing "Type N"; we keep that as a silver label.
Download on a machine that can reach Hugging Face: dataset `geoka/EmeraldData`.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from ..extract.claims import parse_year
from ..schema import Claim, ClaimType

_TYPE = re.compile(r"\bType\s*(\d+)\b", re.IGNORECASE)
_SLUG = re.compile(r"[^a-z0-9]+")

# EmeraldData spells some companies several ways (checked against the CSV,
# 2026-12-14). Map each spelling to one organisation id.
COMPANY_ALIASES = {
    "amazon web services": "amazon",
    "evgo / amazon": "amazon",
    "shell energy": "shell",
    "lufthansa": "lufthansa-group",
    "nestle": "nestle",
    "nestlé": "nestle",
    "nestlé uk": "nestle",
    "keurig dr pepper inc.": "keurig-dr-pepper",
}


class EmeraldItem(BaseModel):
    unique_id: int
    claim: str
    gold_label: str
    company: str
    justification: str = ""

    @property
    def silver_type(self) -> Optional[int]:
        m = _TYPE.search(self.justification)
        return int(m.group(1)) if m else None

    @property
    def org_id(self) -> str:
        key = self.company.strip().lower()
        return COMPANY_ALIASES.get(key) or _SLUG.sub("-", key).strip("-")


def load_emeralddata(path: str | Path, limit: Optional[int] = None) -> list[EmeraldItem]:
    items = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            items.append(
                EmeraldItem(
                    unique_id=int(row["unique_id"]),
                    claim=row["claim"].strip(),
                    gold_label=row["gold_label"].strip().lower(),
                    company=row["company"].strip(),
                    justification=(row.get("justification") or "").strip(),
                )
            )
            if limit is not None and len(items) >= limit:
                break
    return items


def claim_from_item(item: EmeraldItem, extractor, cfg: dict, period: int) -> Claim:
    """Type one benchmark claim. The whole claim text is kept as the span;
    the extractor only supplies type, KPIs, values and scopes."""
    kpi_names = list(cfg.get("kpis", {}).keys())
    raws = extractor.extract(item.claim, item.company, period, kpi_names) or []
    raw = max(raws, key=lambda r: len(r.get("span", "")), default={})
    try:
        ctype = ClaimType(str(raw.get("claim_type", "vague")).lower())
    except ValueError:
        ctype = ClaimType.VAGUE
    return Claim(
        id=f"emerald#{item.unique_id}",
        org=item.org_id,
        report_id="emeralddata",
        span=item.claim,
        claim_type=ctype,
        period=min(parse_year(raw.get("period")) or period, period),  # a future year is a target year
        kpis=[k for k in raw.get("kpis", []) if k in kpi_names],
        scopes=raw.get("scopes", []) or [],
        entities=[item.company, *(raw.get("entities") or [])],
        claimed_value=raw.get("claimed_value"),
        claimed_unit=raw.get("claimed_unit"),
        claimed_boundary=raw.get("claimed_boundary"),
        neutrality=bool(raw.get("neutrality", False)),
    )


def split_items(items: list[EmeraldItem], split: str, dev_frac: float = 0.3, seed: int = 13) -> list[EmeraldItem]:
    """Stratified (by gold label) dev/test split with a fixed seed.

    Tune rules and thresholds on "dev" only; report final numbers on "test".
    """
    if split == "all":
        return items
    import random

    rng = random.Random(seed)
    dev_ids: set[int] = set()
    for label in sorted({i.gold_label for i in items}):
        ids = sorted(i.unique_id for i in items if i.gold_label == label)
        rng.shuffle(ids)
        dev_ids.update(ids[: round(len(ids) * dev_frac)])
    keep = (lambda i: i.unique_id in dev_ids) if split == "dev" else (lambda i: i.unique_id not in dev_ids)
    return [i for i in items if keep(i)]
