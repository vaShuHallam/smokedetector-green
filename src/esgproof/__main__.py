"""Command line.

  python -m esgproof assess GRAPH.json CLAIMS.json [--json]
  python -m esgproof extract REPORT.pdf --org ID --period YEAR [--name "Company"] [--extractor llm|heuristic] [--out claims.json]
  python -m esgproof eval-emerald emerald_data.csv [--graph GRAPH.json] [--extractor heuristic|llm] [--limit N] [--out results.json]
"""

from __future__ import annotations

import argparse

import yaml
import json
import sys
from pathlib import Path

from . import assess, load_claims, load_config, load_graph
from .schema import EvidenceGraph


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def _extractor(name: str, cfg: dict, provider=None):
    from .extract import HeuristicExtractor, LLMExtractor, client_from_config

    if name == "llm":
        return LLMExtractor(client_from_config(cfg, provider))
    return HeuristicExtractor(vague_terms=cfg["rules"].get("vague_terms"))


def cmd_assess(args, cfg) -> None:
    result = assess(load_claims(args.claims), load_graph(args.graph), cfg)
    if args.json:
        print(result.model_dump_json(indent=2))
        return
    print(f"Report {result.report_id}: {result.verdict.value.upper()}  "
          f"(ESG-KAS {result.esg_kas:.2f}, coverage {result.coverage:.0%})")
    print(f"  {result.verdict_reason}\n")
    for p in result.proofs:
        codes = ",".join(r["code"] for r in p.reasons) or "-"
        print(f"[{p.claim_id}] {p.label.value:<12} {codes:<8} w={p.weight:.2f}  {p.span}")
        for r in p.reasons:
            print(f"      {r['code']} {r['name']}: {r['detail']}")


def cmd_extract(args, cfg) -> None:
    from .extract import extract_claims, parse_pdf, parse_text

    path = Path(args.report)
    max_chars = cfg["extraction"]["max_passage_chars"]
    if path.suffix.lower() == ".pdf":
        report = parse_pdf(path, report_id=args.report_id, max_chars=max_chars)
    else:
        report = parse_text(path.read_text(encoding="utf-8"), report_id=args.report_id or path.stem, max_chars=max_chars)
    result = extract_claims(
        report, _extractor(args.extractor, cfg, args.provider), cfg, org=args.org, period=args.period,
        org_name=args.name, prefilter=cfg["extraction"]["prefilter"], max_passages=args.max_passages,
    )
    payload = {"claims": [c.model_dump(mode="json") for c in result.claims],
               "_extraction": {k: v for k, v in result.model_dump(mode="json").items() if k != "claims"}}
    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    print(f"{len(result.claims)} claims from {result.n_passages_sent}/{result.n_passages} passages "
          f"({result.extractor}); {len(result.dropped)} dropped", file=sys.stderr)


def cmd_eval_emerald(args, cfg) -> None:
    if args.disable:
        cfg["rules"]["disabled"] = list(args.disable)
    from .datasets import claim_from_item, load_emeralddata
    from .evaluate import binary_metrics, reason_type_table, to_binary
    from .pipeline import assess_claim

    from .datasets import split_items

    items = split_items(load_emeralddata(args.csv), args.split)
    if args.limit:
        items = items[: args.limit]
    if args.set:
        for kv in args.set:  # e.g. rules.R1_mode=lenient
            path, _, value = kv.partition("=")
            node = cfg
            *parents, leaf = path.split(".")
            for k in parents:
                node = node.setdefault(k, {})
            node[leaf] = yaml.safe_load(value)
    graph = load_graph(args.graph) if args.graph else EvidenceGraph()
    ext = _extractor(args.extractor, cfg, args.provider)
    text = None
    if args.text_dir:
        from .extract import client_from_config
        from .text_evidence import StanceJudge, load_emeraldmind_text

        index = load_emeraldmind_text(args.text_dir, max_chars=cfg.get("text", {}).get("max_chars", 900))
        judge = StanceJudge(client_from_config(cfg, args.provider),
                            allow_contradicts=cfg.get("text", {}).get("contradictions", True))
        text = (index, judge)
        print(f"Text evidence: {len(index.passages)} passages from {len(index.orgs())} organisations", file=sys.stderr)
    gold, pred, rows, per_item, errors = [], [], [], [], []
    in_a_row = 0
    for it in items:
        # Use the company's own report year when the graph has one.
        years = [d.published_on.year for d in graph.documents_of(it.org_id)]
        try:
            claim = claim_from_item(it, ext, cfg, max(years) if years else args.period)
        except Exception as exc:  # one failed call must not end a long run
            errors.append({"unique_id": it.unique_id, "error": str(exc)[:300]})
            print(f"  claim {it.unique_id}: extraction failed, skipped ({str(exc)[:120]})", file=sys.stderr)
            in_a_row += 1
            if in_a_row >= 5:
                if args.out and per_item:  # keep what finished, without overwriting a full earlier result
                    partial = Path(args.out).with_suffix(".partial.json")
                    partial.write_text(json.dumps({"metrics": binary_metrics(gold, pred), "items": per_item,
                                                   "errors": errors, "stopped_early": True}, indent=2), encoding="utf-8")
                    print(f"Saved {len(per_item)} finished claims to {partial}", file=sys.stderr)
                sys.exit("Stopping: 5 claims in a row failed. Check the model server, API key or quota. "
                         "Last error: " + errors[-1]["error"][:200])
            continue
        in_a_row = 0
        try:
            proof = assess_claim(claim, graph, cfg, text=text)
        except Exception as exc:  # e.g. the judge call failed
            errors.append({"unique_id": it.unique_id, "error": "judge: " + str(exc)[:290]})
            print(f"  claim {it.unique_id}: evidence judging failed, skipped ({str(exc)[:120]})", file=sys.stderr)
            in_a_row += 1
            if in_a_row >= 5:
                sys.exit("Stopping: 5 claims in a row failed. Last error: " + errors[-1]["error"][:200])
            continue
        codes = [r["code"] for r in proof.reasons]
        gold.append(it.gold_label)
        pred.append(to_binary(proof.label))
        rows.append((it.silver_type, codes))
        per_item.append({"unique_id": it.unique_id, "gold": it.gold_label, "label": proof.label.value,
                         "reasons": codes, "silver_type": it.silver_type, "claim_type": claim.claim_type.value,
                         "evidence": [{"kind": e.kind, "stance": e.stance, "page": e.doc_page, "text": e.text[:300]}
                                      for e in proof.evidence if e.stance != "neutral"][:5]})
    out = {"metrics": binary_metrics(gold, pred), "n_extraction_errors": len(errors), "errors": errors,
           "type_vs_reason": reason_type_table(rows),
           "extractor": args.extractor, "config_version": cfg["config_version"], "split": args.split,
           "overrides": args.set or [], "items": per_item}
    payload = json.dumps(out, indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    m = out["metrics"]
    clients = [getattr(ext, "client", None), text[1].client if text else None]
    for c in {id(c): c for c in clients if c is not None and hasattr(c, "hits")}.values():
        print(f"  cache: {c.hits} reused, {c.misses} new model calls ({c.path})", file=sys.stderr)
    print(f"errors={len(errors)} n={m['n']} coverage={m['coverage']:.0%} acc_covered={m['accuracy_covered']:.3f} "
          f"acc_all={m['accuracy_all']:.3f} macroF1_covered={m['macro_f1_covered']:.3f}", file=sys.stderr)
    if not args.out:
        print(payload)


def cmd_build_graph(args, cfg) -> None:
    from .adapters import graph_to_json, load_emeraldmind_kpis

    graph, report = load_emeraldmind_kpis(args.kpis_dir)
    Path(args.out).write_text(json.dumps(graph_to_json(graph), indent=1), encoding="utf-8")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), file=sys.stderr)


def main(argv=None) -> None:
    _load_env()
    ap = argparse.ArgumentParser(prog="esgproof", description="Explainable evidence assessment of ESG claims.")
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("assess", help="assess claims against an evidence graph")
    a.add_argument("graph")
    a.add_argument("claims")
    a.add_argument("--json", action="store_true")

    e = sub.add_parser("extract", help="extract claims from a report (.pdf or .txt)")
    e.add_argument("report")
    e.add_argument("--org", required=True, help="organisation id used in the graph")
    e.add_argument("--period", type=int, required=True, help="reporting year")
    e.add_argument("--name", help="company name shown to the extractor")
    e.add_argument("--report-id")
    e.add_argument("--extractor", choices=["llm", "heuristic"], default="heuristic")
    e.add_argument("--max-passages", type=int, help="cap LLM calls while testing")
    e.add_argument("--provider", help="llm provider block: local, gpu or api")
    e.add_argument("--out")

    v = sub.add_parser("eval-emerald", help="evaluate on the EmeraldData CSV")
    v.add_argument("csv")
    v.add_argument("--graph", help="evidence graph JSON (milestone 3); empty graph if omitted")
    v.add_argument("--extractor", choices=["llm", "heuristic"], default="heuristic")
    v.add_argument("--period", type=int, default=2023)
    v.add_argument("--limit", type=int)
    v.add_argument("--provider", help="llm provider block: local, gpu or api")
    v.add_argument("--split", choices=["all", "dev", "test"], default="all",
                   help="stratified 30/70 dev/test split (seed 13): tune on dev, report on test")
    v.add_argument("--set", nargs="*", help="override config values, e.g. rules.R1_mode=lenient")
    v.add_argument("--text-dir", help="unpacked text.tar.gz: adds judged report passages as evidence (needs an LLM)")
    v.add_argument("--disable", nargs="*", default=[], help="rule codes to switch off, e.g. R2")
    v.add_argument("--out")

    b = sub.add_parser("build-graph", help="build an evidence graph from EmeraldMind's kpis.tar.gz (unpacked)")
    b.add_argument("kpis_dir")
    b.add_argument("--out", required=True)
    b.add_argument("--report", help="write mapping stats and value conflicts here")

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    {"assess": cmd_assess, "extract": cmd_extract, "eval-emerald": cmd_eval_emerald, "build-graph": cmd_build_graph}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
