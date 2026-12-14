"""Build an EvidenceGraph from EmeraldMind's released KPI extractions.

Input: `datasets/data/kpis.tar.gz` from github.com/ai4greenwashing/EmeraldMind,
unpacked to <dir>/<company>_<year>_kpis/page_NNN_kpis.json. Each entry has a
title, the page, and observations with value, unit, kind (achieved, target,
baseline, projection), year, target_year, baseline_year and a source snippet.

The KPIs were extracted by EmeraldMind's own pipeline, so the graph inherits
its extraction errors. Units are normalised; titles are mapped to the KPI
registry by keyword rules; anything unmapped is counted but left out.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Optional

from ..schema import Document, EvidenceGraph, Goal, KPIObservation, Organisation, SourceType

# Folder company names -> organisation ids used by the EmeraldData loader.
ORG_IDS = {
    "lufthansa": "lufthansa-group",
    "keurig": "keurig-dr-pepper",
    "etihad": "etihad-airways",
    "hsbc": "hsbc-uk",
    "naturepedic2023": "naturepedic",
}
ORG_NAMES = {
    "amazon": "Amazon", "shell": "Shell", "starbucks": "Starbucks", "lufthansa-group": "Lufthansa Group",
    "keurig-dr-pepper": "Keurig Dr Pepper", "etihad-airways": "Etihad Airways", "hsbc-uk": "HSBC UK",
    "shein": "SHEIN", "zara": "Zara", "delta": "Delta", "interface": "Interface", "allbirds": "Allbirds",
}

_PER = re.compile(r"\bper\b|intensity|/", re.I)


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------


def normalise_unit(unit: Optional[str]) -> Optional[tuple[str, float]]:
    """Return (canonical unit, multiplier) or None if not a unit we use.

    Note: "mtCO2e"/"MT CO2e" is read as metric tonnes (x1), "MMT" as million.
    Reports are inconsistent here; spot-check large values.
    """
    if not unit:
        return None
    u = unit.strip()
    low = u.lower().replace("₂", "2").replace("-", "").replace("_", " ")
    if "/" in low or " per " in low:
        return None  # intensities
    if low in ("%", "percent", "percentage"):
        return "%", 1.0
    if "co2" in low or "ghg" in low:
        if "million" in low or low.startswith("mmt"):
            return "tCO2e", 1e6
        if "thousand" in low or low.startswith("kt"):
            return "tCO2e", 1e3
        if low.startswith("kg"):
            return "tCO2e", 1e-3
        return "tCO2e", 1.0
    if "wh" in low or low in ("gj", "tj"):
        if "million" in low:
            return "MWh", 1e6
        if low.startswith("gwh"):
            return "MWh", 1e3
        if low.startswith("kwh"):
            return "MWh", 1e-3
        if low.startswith("mwh"):
            return "MWh", 1.0
        if low == "gj":
            return "MWh", 1 / 3.6
        if low == "tj":
            return "MWh", 1000 / 3.6
        return None
    if "cubic" in low or low in ("m3", "m³") or "liter" in low or "litre" in low:
        if "million" in low:
            return "m3", 1e6
        if "mega" in low or low.startswith("ml"):
            return "m3", 1e3
        if "thousand" in low:
            return "m3", 1e3
        if "cubic" in low or "m3" in low:
            return "m3", 1.0
        return "m3", 1e-3  # litres
    if re.fullmatch(r"(million |thousand )?(metric )?(t|ton|tons|tonne|tonnes|mt)", low):
        if low.startswith("million"):
            return "t", 1e6
        if low.startswith("thousand"):
            return "t", 1e3
        return "t", 1.0
    if low == "kg":
        return "t", 1e-3
    return None


# --------------------------------------------------------------------------
# KPI mapping
# --------------------------------------------------------------------------

_EMISSION = re.compile(r"emission|ghg|greenhouse|carbon footprint", re.I)
_PARTIAL = re.compile(r"category|breakdown|by business|by region|by country|flaring|methane|supply chain|from |avoided|offset", re.I)


def map_kpi(title: str, unit: str) -> Optional[str]:
    t = title.lower()
    if _PER.search(t):
        return None
    if unit in ("tCO2e", "t") and _EMISSION.search(t):
        if _PARTIAL.search(t) or "location-based" in t:
            return None
        scopes = {int(s) for s in re.findall(r"scope\s*(\d)", t)}
        if scopes == {1}:
            return "ghg_scope1"
        if scopes == {2}:
            return "ghg_scope2"
        if scopes == {3}:
            return "ghg_scope3"
        if scopes == {1, 2}:
            return "ghg_scope12"
        if not scopes and re.search(r"\b(total|net|overall)\b", t):
            return "ghg_total"
        if not scopes and "direct" in t and "indirect" not in t:
            return "ghg_scope1"
        return None
    if unit == "%":
        if "renewable" in t and "non-renewable" not in t and re.search(r"energy|electricity", t):
            return "energy_renewable_share"
        if "packaging" in t and "recycl" in t:
            return "packaging_recyclable_share"
        if "waste" in t and re.search(r"recycl|divert", t):
            return "waste_recycled_share"
        return None
    if unit == "MWh" and "energy" in t and re.search(r"consum|use\b|used", t) and "renewable" not in t:
        return "energy_consumption"
    if unit == "m3" and "water" in t and "withdr" in t:
        return "water_withdrawal"
    if unit == "t" and re.search(r"total waste|waste generated", t):
        return "waste_total"
    return None


# --------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------

_FOLDER = re.compile(r"^(?P<company>.+)_(?P<year>\d{4})_kpis$")


def _org_id(company: str) -> str:
    return ORG_IDS.get(company, company)


def load_emeraldmind_kpis(kpis_dir: str | Path) -> tuple[EvidenceGraph, dict]:
    """Return the graph and a stats dict (mapped, unmapped, conflicts)."""
    root = Path(kpis_dir)
    folders = sorted(p for p in root.rglob("*_kpis") if p.is_dir() and _FOLDER.match(p.name))
    stats = Counter()
    conflicts: list[dict] = []
    nodes: list = []
    orgs: dict[str, Organisation] = {}

    for folder in folders:
        m = _FOLDER.match(folder.name)
        company, year = m["company"], int(m["year"])
        org = _org_id(company)
        doc_id = f"{company}_{year}"
        orgs.setdefault(org, Organisation(id=org, name=ORG_NAMES.get(org, company.replace("_", " ").title())))
        nodes.append(Document(
            id=doc_id, org=org, title=f"{ORG_NAMES.get(org, company)} sustainability report {year}",
            source_type=SourceType.SELF_REPORTED, publisher=ORG_NAMES.get(org, company),
            published_on=date(year, 12, 31),  # proxy: real publication dates are not in the release
        ))

        obs_by_key: dict[tuple, list[tuple[float, int, str]]] = defaultdict(list)
        goal_by_key: dict[tuple, dict] = {}
        for f in sorted(folder.glob("*_kpis.json")):
            try:
                entries = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                stats["bad_files"] += 1
                continue
            for e in entries:
                page = e.get("page")
                obs_list = e.get("observations") or []
                for o in obs_list:
                    stats["observations"] += 1
                    nu = normalise_unit(o.get("unit"))
                    if nu is None or o.get("value") is None:
                        stats["unmapped_unit"] += 1
                        continue
                    unit, mult = nu
                    kpi = map_kpi(e.get("title", ""), unit)
                    if kpi is None:
                        stats["unmapped_title"] += 1
                        continue
                    try:
                        value = float(o["value"]) * mult
                    except (TypeError, ValueError):
                        stats["bad_value"] += 1
                        continue
                    kind = (o.get("kind") or "").lower()
                    if kind in ("achieved", "absolute"):
                        period = o.get("year") or year
                        if period > year:
                            stats["future_achieved_skipped"] += 1
                            continue
                        obs_by_key[(kpi, int(period), unit)].append((value, page, o.get("snippet", "")))
                        stats["mapped_observation"] += 1
                    elif kind == "baseline" and o.get("year") or kind == "baseline" and o.get("baseline_year"):
                        by = o.get("baseline_year") or o.get("year")
                        obs_by_key[(kpi, int(by), unit)].append((value, page, o.get("snippet", "")))
                        stats["mapped_baseline"] += 1
                    elif kind == "target" and o.get("target_year"):
                        base = next((b for b in obs_list if (b.get("kind") or "").lower() == "baseline"), None)
                        base_val = None
                        if base and base.get("value") is not None:
                            bu = normalise_unit(base.get("unit"))
                            if bu and bu[0] == unit:
                                base_val = float(base["value"]) * bu[1]
                        key = (kpi, int(o["target_year"]), round(value, 6), unit)
                        goal_by_key.setdefault(key, {
                            "baseline_year": o.get("baseline_year") or (base or {}).get("year"),
                            "baseline_value": base_val, "page": page,
                        })
                        stats["mapped_target"] += 1
                    else:
                        stats["other_kind_skipped"] += 1

        for (kpi, period, unit), vals in obs_by_key.items():
            values = Counter(round(v, 3) for v, _, _ in vals)
            ranked = values.most_common(2)
            best, count = ranked[0]
            if len(values) > 1:
                clear = count > ranked[1][1]
                conflicts.append({"doc": doc_id, "kpi": kpi, "period": period, "values": dict(values),
                                  "kept": best if clear else None})
                if not clear:
                    # No majority: the extraction mixed sub-totals, segments or units.
                    # Dropping it is safer than a value that could wrongly contradict a claim.
                    stats["ambiguous_dropped"] += 1
                    continue
            page = next(p for v, p, _ in vals if round(v, 3) == best)
            nodes.append(KPIObservation(
                id=f"{doc_id}:{kpi}:{period}", org=org, kpi=kpi, value=best, unit=unit, period=period,
                scope={"ghg_scope1": 1, "ghg_scope2": 2, "ghg_scope3": 3}.get(kpi),
                document_id=doc_id, page=page,
            ))
        for i, ((kpi, ty, value, unit), g) in enumerate(sorted(goal_by_key.items(), key=lambda kv: kv[0][:2])):
            nodes.append(Goal(
                id=f"{doc_id}:goal:{kpi}:{ty}:{i}", org=org, kpi=kpi, target_value=value, target_year=ty,
                baseline_value=g["baseline_value"], baseline_year=g["baseline_year"],
                document_id=doc_id, page=g["page"],
            ))

    graph = EvidenceGraph()
    graph.add_all([*orgs.values(), *nodes])
    summary = dict(stats)
    summary.update({
        "reports": len(folders),
        "organisations": len(orgs),
        "kpi_observation_nodes": sum(isinstance(n, KPIObservation) for n in nodes),
        "goal_nodes": sum(isinstance(n, Goal) for n in nodes),
        "conflicting_values": len(conflicts),
    })
    return graph, {"summary": summary, "conflicts": conflicts}


def graph_to_json(graph: EvidenceGraph) -> dict:
    """Serialise to the JSON layout `esgproof.io.load_graph` reads."""
    sections = {"Organisation": "organisations", "Document": "documents", "KPIObservation": "observations",
                "Goal": "goals", "OffsetPurchase": "offsets", "ExternalFinding": "findings"}
    out: dict[str, list] = {v: [] for v in sections.values()}
    for _, d in graph.g.nodes(data=True):
        if "kind" in d:
            out[sections[d["kind"]]].append(d["model"].model_dump(mode="json"))
    return out
